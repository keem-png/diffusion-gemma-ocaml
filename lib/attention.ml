(** Multi-head self-attention with RoPE and dual-mode (causal prefix + bidirectional canvas) additive mask. *)

open Torch

module Linear = struct
  type t = { weight : Tensor.t }

  let create vs ~input_dim ~output_dim =
    let bound = 1.0 /. Float.sqrt (float_of_int input_dim) in
    let weight =
      Var_store.new_var
        vs
        ~shape:[ output_dim; input_dim ]
        ~init:(Var_store.Init.Uniform (-.bound, bound))
        ~name:"weight"
    in
    { weight }

  let forward t x =
    Tensor.matmul x (Tensor.transpose t.weight ~dim0:0 ~dim1:1)
end

type t =
  { q_proj : Linear.t
  ; k_proj : Linear.t
  ; v_proj : Linear.t
  ; o_proj : Linear.t
  ; n_heads : int
  ; head_dim : int
  ; scale : float
  }

let create vs (cfg : Config.t) =
  Config.validate cfg;
  let d_model = cfg.d_model in
  let head_dim = Config.head_dim cfg in
  let q_proj =
    Linear.create Var_store.(vs / "q_proj") ~input_dim:d_model ~output_dim:d_model
  in
  let k_proj =
    Linear.create Var_store.(vs / "k_proj") ~input_dim:d_model ~output_dim:d_model
  in
  let v_proj =
    Linear.create Var_store.(vs / "v_proj") ~input_dim:d_model ~output_dim:d_model
  in
  let o_proj =
    Linear.create Var_store.(vs / "o_proj") ~input_dim:d_model ~output_dim:d_model
  in
  let scale = 1.0 /. Float.sqrt (float_of_int head_dim) in
  { q_proj; k_proj; v_proj; o_proj; n_heads = cfg.n_heads; head_dim; scale }

(** Build a [[P + C; P + C]] additive attention mask:
    - Prefix positions [0 .. P-1] attend causally ([j <= i]: 0.0, [j > i]: -inf).
    - Canvas positions [P .. P+C-1] attend to the full prefix and all canvas tokens ([j < P+C]: 0.0). *)
let build_dual_mask ?(device = Device.Cpu) ~prefix_len ~canvas_len () =
  if prefix_len < 0 then
    invalid_arg
      (Printf.sprintf "Attention.build_dual_mask: prefix_len (%d) must be >= 0" prefix_len);
  if canvas_len < 0 then
    invalid_arg
      (Printf.sprintf "Attention.build_dual_mask: canvas_len (%d) must be >= 0" canvas_len);
  let total_len = prefix_len + canvas_len in
  if total_len <= 0 then
    invalid_arg "Attention.build_dual_mask: prefix_len + canvas_len must be positive";
  let data = Array.make (total_len * total_len) 0.0 in
  for i = 0 to prefix_len - 1 do
    let row = i * total_len in
    for j = i + 1 to total_len - 1 do
      data.(row + j) <- Float.neg_infinity
    done
  done;
  Tensor.no_grad (fun () ->
      Tensor.of_float1 ~device data |> Tensor.reshape ~shape:[ total_len; total_len ])

let prepare_mask ~device ~seq_len mask =
  let mask = Tensor.to_device ~device mask in
  match Tensor.shape mask with
  | [ r; c ] ->
    if r <> seq_len || c <> seq_len then
      invalid_arg
        (Printf.sprintf
           "Attention.forward: expected 2D attn_mask [%d, %d], got [%d, %d]"
           seq_len
           seq_len
           r
           c);
    Tensor.reshape mask ~shape:[ 1; 1; seq_len; seq_len ]
  | [ _; _; r; c ] ->
    if r <> seq_len || c <> seq_len then
      invalid_arg
        (Printf.sprintf
           "Attention.forward: expected 4D attn_mask [*, *, %d, %d], got [*, *, %d, %d]"
           seq_len
           seq_len
           r
           c);
    mask
  | dims ->
    let shape_str = dims |> List.map string_of_int |> String.concat ", " in
    invalid_arg
      (Printf.sprintf
         "Attention.forward: expected 2D or 4D attn_mask, got [%s]"
         shape_str)

let forward ?attn_mask t ~rope x =
  match Tensor.shape x with
  | [ batch; seq_len; d_model ] ->
    let expected_d = t.n_heads * t.head_dim in
    if d_model <> expected_d then
      invalid_arg
        (Printf.sprintf
           "Attention.forward: expected d_model=%d, got %d"
           expected_d
           d_model);
    let device = Tensor.device x in
    let split_heads tensor =
      tensor
      |> Tensor.reshape ~shape:[ batch; seq_len; t.n_heads; t.head_dim ]
      |> Tensor.transpose ~dim0:1 ~dim1:2
    in
    let q = Linear.forward t.q_proj x |> split_heads in
    let k = Linear.forward t.k_proj x |> split_heads in
    let v = Linear.forward t.v_proj x |> split_heads in
    let q, k = Rope.apply_qk rope ~q ~k in
    let scale = Tensor.f t.scale |> Tensor.to_device ~device in
    let scores =
      Tensor.matmul q (Tensor.transpose k ~dim0:(-2) ~dim1:(-1))
      |> fun s -> Tensor.mul s scale
    in
    let scores =
      match attn_mask with
      | None -> scores
      | Some mask -> Tensor.add scores (prepare_mask ~device ~seq_len mask)
    in
    let attn_weights = Tensor.softmax scores ~dim:(-1) ~dtype:(T Float) in
    let context =
      Tensor.matmul attn_weights v
      |> Tensor.transpose ~dim0:1 ~dim1:2
      |> Tensor.contiguous
      |> Tensor.reshape ~shape:[ batch; seq_len; d_model ]
    in
    Linear.forward t.o_proj context
  | dims ->
    let shape_str = dims |> List.map string_of_int |> String.concat ", " in
    invalid_arg
      (Printf.sprintf
         "Attention.forward: expected 3D tensor [B, seq_len, d_model], got [%s]"
         shape_str)

let forward_dual t ~rope ~prefix_len ~canvas_len x =
  let attn_mask = build_dual_mask ~device:(Tensor.device x) ~prefix_len ~canvas_len () in
  forward ~attn_mask t ~rope x
