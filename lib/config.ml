(** Model hyperparameters for Diffusion Gemma. *)

type t =
  { d_model : int
  ; n_heads : int
  ; n_layers : int
  ; vocab_size : int
  ; canvas_len : int
  ; mask_id : int
  ; d_ff : int
  ; rope_theta : float
  ; rms_norm_eps : float
  }

let default =
  { d_model = 256
  ; n_heads = 4
  ; n_layers = 4
  ; vocab_size = 8192
  ; canvas_len = 256
  ; mask_id = 0
  ; d_ff = 1024
  ; rope_theta = 10000.0
  ; rms_norm_eps = 1e-6
  }

let head_dim cfg =
  if cfg.n_heads <= 0 then
    invalid_arg "Config.head_dim: n_heads must be positive";
  if cfg.d_model mod cfg.n_heads <> 0 then
    invalid_arg
      (Printf.sprintf
         "Config.head_dim: d_model (%d) must be divisible by n_heads (%d)"
         cfg.d_model
         cfg.n_heads);
  cfg.d_model / cfg.n_heads

let validate cfg =
  let hd = head_dim cfg in
  if cfg.d_model <= 0 then invalid_arg "Config.validate: d_model must be positive";
  if cfg.n_layers <= 0 then invalid_arg "Config.validate: n_layers must be positive";
  if cfg.vocab_size <= 0 then invalid_arg "Config.validate: vocab_size must be positive";
  if cfg.canvas_len <= 0 then invalid_arg "Config.validate: canvas_len must be positive";
  if cfg.d_ff <= 0 then invalid_arg "Config.validate: d_ff must be positive";
  if cfg.mask_id < 0 || cfg.mask_id >= cfg.vocab_size then
    invalid_arg "Config.validate: mask_id must be in [0, vocab_size)";
  if hd mod 2 <> 0 then
    invalid_arg
      (Printf.sprintf "Config.validate: head_dim (%d) must be even for RoPE" hd);
  if cfg.rope_theta <= 0.0 then invalid_arg "Config.validate: rope_theta must be positive";
  if cfg.rms_norm_eps <= 0.0 then
    invalid_arg "Config.validate: rms_norm_eps must be positive"
