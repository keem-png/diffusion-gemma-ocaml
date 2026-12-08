(** Precomputed Rotary Position Embeddings (RoPE). *)

open Torch

type t =
  { cos : Tensor.t
  ; sin : Tensor.t
  ; head_dim : int
  ; max_seq_len : int
  }

let create ?(device = Device.Cpu) ?(theta = 10000.0) ~head_dim ~max_seq_len () =
  if head_dim <= 0 || head_dim mod 2 <> 0 then
    invalid_arg
      (Printf.sprintf "Rope.create: head_dim (%d) must be positive and even" head_dim);
  if max_seq_len <= 0 then
    invalid_arg
      (Printf.sprintf "Rope.create: max_seq_len (%d) must be positive" max_seq_len);
  if theta <= 0.0 then invalid_arg "Rope.create: theta must be positive";
  let half = head_dim / 2 in
  let inv_freqs =
    Array.init half (fun i ->
        1.0 /. (theta ** (float_of_int (2 * i) /. float_of_int head_dim)))
  in
  let cos_data = Array.make (max_seq_len * half) 0.0 in
  let sin_data = Array.make (max_seq_len * half) 0.0 in
  for pos = 0 to max_seq_len - 1 do
    let p = float_of_int pos in
    let base = pos * half in
    for i = 0 to half - 1 do
      let angle = p *. inv_freqs.(i) in
      cos_data.(base + i) <- Float.cos angle;
      sin_data.(base + i) <- Float.sin angle
    done
  done;
  Tensor.no_grad (fun () ->
      let cos =
        Tensor.of_float1 ~device cos_data |> Tensor.reshape ~shape:[ max_seq_len; half ]
      in
      let sin =
        Tensor.of_float1 ~device sin_data |> Tensor.reshape ~shape:[ max_seq_len; half ]
      in
      { cos; sin; head_dim; max_seq_len })

let of_config ?device ?max_seq_len (cfg : Config.t) =
  Config.validate cfg;
  let max_seq_len = Option.value max_seq_len ~default:cfg.canvas_len in
  create
    ?device
    ~theta:cfg.rope_theta
    ~head_dim:(Config.head_dim cfg)
    ~max_seq_len
    ()

let apply ?(offset = 0) t x =
  match Tensor.shape x with
  | [ _batch; _n_heads; seq_len; hd ] ->
    if hd <> t.head_dim then
      invalid_arg
        (Printf.sprintf
           "Rope.apply: expected head_dim=%d, got %d"
           t.head_dim
           hd);
    if offset < 0 || offset + seq_len > t.max_seq_len then
      invalid_arg
        (Printf.sprintf
           "Rope.apply: slice [%d, %d) exceeds max_seq_len=%d"
           offset
           (offset + seq_len)
           t.max_seq_len);
    let half = hd / 2 in
    let cos =
      Tensor.narrow t.cos ~dim:0 ~start:offset ~length:seq_len
      |> Tensor.reshape ~shape:[ 1; 1; seq_len; half ]
    in
    let sin =
      Tensor.narrow t.sin ~dim:0 ~start:offset ~length:seq_len
      |> Tensor.reshape ~shape:[ 1; 1; seq_len; half ]
    in
    let x1 = Tensor.narrow x ~dim:(-1) ~start:0 ~length:half in
    let x2 = Tensor.narrow x ~dim:(-1) ~start:half ~length:half in
    let rot1 = Tensor.sub (Tensor.mul x1 cos) (Tensor.mul x2 sin) in
    let rot2 = Tensor.add (Tensor.mul x1 sin) (Tensor.mul x2 cos) in
    Tensor.cat [ rot1; rot2 ] ~dim:(-1)
  | dims ->
    let shape_str =
      dims |> List.map string_of_int |> String.concat ", "
    in
    invalid_arg
      (Printf.sprintf
         "Rope.apply: expected 4D tensor [B, n_heads, seq_len, head_dim], got [%s]"
         shape_str)

let apply_qk ?offset t ~q ~k = (apply ?offset t q, apply ?offset t k)
