(** Transformer block with RMSNorm, RoPE self-attention, and SwiGLU MLP. *)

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

module Rms_norm = struct
  type t =
    { weight : Tensor.t
    ; eps : float
    ; dim : int
    }

  let create vs ~dim ?(eps = 1e-6) () =
    let weight =
      Var_store.new_var vs ~shape:[ dim ] ~init:Var_store.Init.Ones ~name:"weight"
    in
    { weight; eps; dim }

  let forward t x =
    let variance =
      Tensor.mean_dim
        (Tensor.mul x x)
        ~dim:(Some [ -1 ])
        ~keepdim:true
        ~dtype:(T Float)
    in
    let eps = Tensor.f t.eps |> Tensor.to_device ~device:(Tensor.device x) in
    let inv_rms = Tensor.rsqrt (Tensor.add variance eps) in
    Tensor.mul (Tensor.mul x inv_rms) t.weight
end

module Swiglu_mlp = struct
  type t =
    { gate_proj : Linear.t
    ; up_proj : Linear.t
    ; down_proj : Linear.t
    }

  let create vs ~d_model ~d_ff =
    let gate_proj =
      Linear.create Var_store.(vs / "gate_proj") ~input_dim:d_model ~output_dim:d_ff
    in
    let up_proj =
      Linear.create Var_store.(vs / "up_proj") ~input_dim:d_model ~output_dim:d_ff
    in
    let down_proj =
      Linear.create Var_store.(vs / "down_proj") ~input_dim:d_ff ~output_dim:d_model
    in
    { gate_proj; up_proj; down_proj }

  let forward t x =
    let gate = Tensor.silu (Linear.forward t.gate_proj x) in
    let up = Linear.forward t.up_proj x in
    Linear.forward t.down_proj (Tensor.mul gate up)
end

module Attention = struct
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

  let forward ?attn_mask t ~rope x =
    match Tensor.shape x with
    | [ batch; seq_len; d_model ] ->
      let expected_d = t.n_heads * t.head_dim in
      if d_model <> expected_d then
        invalid_arg
          (Printf.sprintf
             "Block.Attention.forward: expected d_model=%d, got %d"
             expected_d
             d_model);
      let split_heads tensor =
        tensor
        |> Tensor.reshape ~shape:[ batch; seq_len; t.n_heads; t.head_dim ]
        |> Tensor.transpose ~dim0:1 ~dim1:2
      in
      let q = Linear.forward t.q_proj x |> split_heads in
      let k = Linear.forward t.k_proj x |> split_heads in
      let v = Linear.forward t.v_proj x |> split_heads in
      let q, k = Rope.apply_qk rope ~q ~k in
      let scale = Tensor.f t.scale |> Tensor.to_device ~device:(Tensor.device x) in
      let scores =
        Tensor.matmul q (Tensor.transpose k ~dim0:(-2) ~dim1:(-1))
        |> fun s -> Tensor.mul s scale
      in
      let scores =
        match attn_mask with
        | None -> scores
        | Some mask -> Tensor.add scores mask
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
      let shape_str =
        dims |> List.map string_of_int |> String.concat ", "
      in
      invalid_arg
        (Printf.sprintf
           "Block.Attention.forward: expected 3D tensor [B, seq_len, d_model], got [%s]"
           shape_str)
end

type t =
  { attn_norm : Rms_norm.t
  ; attn : Attention.t
  ; mlp_norm : Rms_norm.t
  ; mlp : Swiglu_mlp.t
  }

let create vs (cfg : Config.t) =
  Config.validate cfg;
  let attn_norm =
    Rms_norm.create
      Var_store.(vs / "attn_norm")
      ~dim:cfg.d_model
      ~eps:cfg.rms_norm_eps
      ()
  in
  let attn = Attention.create Var_store.(vs / "attn") cfg in
  let mlp_norm =
    Rms_norm.create
      Var_store.(vs / "mlp_norm")
      ~dim:cfg.d_model
      ~eps:cfg.rms_norm_eps
      ()
  in
  let mlp =
    Swiglu_mlp.create Var_store.(vs / "mlp") ~d_model:cfg.d_model ~d_ff:cfg.d_ff
  in
  { attn_norm; attn; mlp_norm; mlp }

let forward ?attn_mask t ~rope x =
  let h =
    x
    |> Rms_norm.forward t.attn_norm
    |> Attention.forward ?attn_mask t.attn ~rope
    |> Tensor.add x
  in
  h
  |> Rms_norm.forward t.mlp_norm
  |> Swiglu_mlp.forward t.mlp
  |> Tensor.add h
