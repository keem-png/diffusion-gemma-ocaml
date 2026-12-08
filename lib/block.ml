(** Transformer block with RMSNorm, RoPE self-attention, and SwiGLU MLP. *)

open Torch

module Linear = Attention.Linear
module Attention = Attention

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
