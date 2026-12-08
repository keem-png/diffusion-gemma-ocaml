open Torch
open Diffusion_gemma

let assert_no_nan_or_inf label tensor =
  let nan_count =
    Tensor.isnan tensor
    |> Tensor.to_type ~type_:(T Int64)
    |> Tensor.sum
    |> Tensor.to_int0_exn
  in
  let inf_count =
    Tensor.isinf tensor
    |> Tensor.to_type ~type_:(T Int64)
    |> Tensor.sum
    |> Tensor.to_int0_exn
  in
  Alcotest.(check int) (label ^ ": zero NaNs") 0 nan_count;
  Alcotest.(check int) (label ^ ": zero Infs") 0 inf_count

let assert_shape label expected tensor =
  Alcotest.(check (list int)) label expected (Tensor.shape tensor)

let test_config_defaults () =
  let cfg = Config.default in
  Config.validate cfg;
  Alcotest.(check int) "d_model" 256 cfg.d_model;
  Alcotest.(check int) "n_heads" 4 cfg.n_heads;
  Alcotest.(check int) "n_layers" 4 cfg.n_layers;
  Alcotest.(check int) "vocab_size" 8192 cfg.vocab_size;
  Alcotest.(check int) "canvas_len" 256 cfg.canvas_len;
  Alcotest.(check int) "mask_id" 0 cfg.mask_id;
  Alcotest.(check int) "head_dim" 64 (Config.head_dim cfg)

let test_rope_shapes_norm_and_relative_pos () =
  let cfg = Config.default in
  let rope = Rope.of_config cfg in
  let hd = Config.head_dim cfg in
  let q = Tensor.randn ~kind:(T Float) [ 2; cfg.n_heads; 32; hd ] in
  let k = Tensor.randn ~kind:(T Float) [ 2; cfg.n_heads; 32; hd ] in
  let q_rot, k_rot = Rope.apply_qk rope ~q ~k in
  assert_shape "q_rot shape" [ 2; cfg.n_heads; 32; hd ] q_rot;
  assert_shape "k_rot shape" [ 2; cfg.n_heads; 32; hd ] k_rot;
  assert_no_nan_or_inf "q_rot" q_rot;
  assert_no_nan_or_inf "k_rot" k_rot;
  (* Verify RoPE preserves L2 norm along head_dim *)
  let norm_sq t =
    Tensor.sum_dim_intlist (Tensor.mul t t) ~dim:(Some [ -1 ]) ~keepdim:false ~dtype:(T Float)
  in
  let max_norm_diff =
    Tensor.sub (norm_sq q_rot) (norm_sq q)
    |> Tensor.abs
    |> Tensor.maximum
    |> Tensor.to_float0_exn
  in
  Alcotest.(check (float 1e-3)) "RoPE preserves vector norm" 0.0 max_norm_diff;
  (* Verify relative-position property: <R(m)u, R(n)v> == <R(m+s)u, R(n+s)v> *)
  let u = Tensor.randn ~kind:(T Float) [ 1; 1; 1; hd ] in
  let v = Tensor.randn ~kind:(T Float) [ 1; 1; 1; hd ] in
  let dot a b = Tensor.sum (Tensor.mul a b) |> Tensor.to_float0_exn in
  let d1 = dot (Rope.apply ~offset:3 rope u) (Rope.apply ~offset:10 rope v) in
  let d2 = dot (Rope.apply ~offset:17 rope u) (Rope.apply ~offset:24 rope v) in
  Alcotest.(check (float 1e-4)) "RoPE relative position invariance" d1 d2;
  (* Verify full canvas_len = 256 *)
  let q_full = Tensor.randn ~kind:(T Float) [ 1; cfg.n_heads; cfg.canvas_len; hd ] in
  let q_full_rot = Rope.apply rope q_full in
  assert_shape "q_full_rot shape" [ 1; cfg.n_heads; cfg.canvas_len; hd ] q_full_rot;
  assert_no_nan_or_inf "q_full_rot" q_full_rot

let test_rms_norm () =
  let cfg = Config.default in
  let vs = Var_store.create ~name:"rms_test" () in
  let norm = Block.Rms_norm.create vs ~dim:cfg.d_model ~eps:cfg.rms_norm_eps () in
  let x = Tensor.randn ~kind:(T Float) [ 2; 16; cfg.d_model ] in
  let y = Block.Rms_norm.forward norm x in
  assert_shape "rms_norm output shape" [ 2; 16; cfg.d_model ] y;
  assert_no_nan_or_inf "rms_norm output" y;
  (* With unit weights, mean(y^2) along last dim should be ~1.0 *)
  let rms =
    Tensor.mean_dim (Tensor.mul y y) ~dim:(Some [ -1 ]) ~keepdim:false ~dtype:(T Float)
    |> Tensor.sqrt
  in
  let max_err =
    Tensor.sub rms (Tensor.ones_like rms)
    |> Tensor.abs
    |> Tensor.maximum
    |> Tensor.to_float0_exn
  in
  Alcotest.(check (float 1e-3)) "RMSNorm produces unit RMS" 0.0 max_err

let test_swiglu_mlp () =
  let cfg = Config.default in
  let vs = Var_store.create ~name:"mlp_test" () in
  let mlp = Block.Swiglu_mlp.create vs ~d_model:cfg.d_model ~d_ff:cfg.d_ff in
  let x = Tensor.randn ~kind:(T Float) [ 2; 16; cfg.d_model ] in
  let y = Block.Swiglu_mlp.forward mlp x in
  assert_shape "swiglu output shape" [ 2; 16; cfg.d_model ] y;
  assert_no_nan_or_inf "swiglu output" y

let test_transformer_block () =
  let cfg = Config.default in
  let rope = Rope.of_config cfg in
  let vs = Var_store.create ~name:"block_test" () in
  let block = Block.create vs cfg in
  let x = Tensor.randn ~kind:(T Float) [ 2; 32; cfg.d_model ] in
  let y = Block.forward block ~rope x in
  assert_shape "block output shape [2, 32, 256]" [ 2; 32; cfg.d_model ] y;
  assert_no_nan_or_inf "block output [2, 32, 256]" y;
  (* Full canvas_len = 256 *)
  let x_full = Tensor.randn ~kind:(T Float) [ 2; cfg.canvas_len; cfg.d_model ] in
  let y_full = Block.forward block ~rope x_full in
  assert_shape
    "block full canvas shape [2, 256, 256]"
    [ 2; cfg.canvas_len; cfg.d_model ]
    y_full;
  assert_no_nan_or_inf "block full canvas output" y_full

let test_transformer_stack () =
  let cfg = Config.default in
  let rope = Rope.of_config cfg in
  let vs = Var_store.create ~name:"stack_test" () in
  let blocks =
    List.init cfg.n_layers (fun i ->
        Block.create Var_store.(vs / "layers" // i) cfg)
  in
  let x = Tensor.randn ~kind:(T Float) [ 2; 32; cfg.d_model ] in
  let y =
    List.fold_left (fun acc blk -> Block.forward blk ~rope acc) x blocks
  in
  assert_shape "4-layer stack output shape" [ 2; 32; cfg.d_model ] y;
  assert_no_nan_or_inf "4-layer stack output" y

let mutate_position x ~pos =
  match Tensor.shape x with
  | [ batch; seq_len; d_model ] ->
    let parts =
      (if pos > 0 then [ Tensor.zeros ~kind:(T Float) [ batch; pos; d_model ] ] else [])
      @ [ Tensor.mul
            (Tensor.randn ~kind:(T Float) [ batch; 1; d_model ])
            (Tensor.f 10.0)
        ]
      @
      if pos + 1 < seq_len then
        [ Tensor.zeros ~kind:(T Float) [ batch; seq_len - pos - 1; d_model ] ]
      else
        []
    in
    Tensor.add x (Tensor.cat parts ~dim:1)
  | _ -> invalid_arg "mutate_position: expected 3D tensor"

let max_diff_at_pos y1 y2 ~pos =
  let slice t = Tensor.narrow t ~dim:1 ~start:pos ~length:1 in
  Tensor.sub (slice y1) (slice y2)
  |> Tensor.abs
  |> Tensor.maximum
  |> Tensor.to_float0_exn

let test_dual_mask_structure () =
  let p = 16 in
  let c = 256 in
  let total = p + c in
  let mask = Attention.build_dual_mask ~prefix_len:p ~canvas_len:c () in
  assert_shape "dual mask shape [P+C, P+C]" [ total; total ] mask;
  let get i j =
    mask
    |> Tensor.narrow ~dim:0 ~start:i ~length:1
    |> Tensor.narrow ~dim:1 ~start:j ~length:1
    |> Tensor.to_float0_exn
  in
  (* Prefix positions 0..P-1 attend causally (j <= i) *)
  Alcotest.(check (float 0.0)) "mask[0, 0] = 0" 0.0 (get 0 0);
  Alcotest.(check bool) "mask[0, 1] = -inf" true (Float.is_infinite (get 0 1) && get 0 1 < 0.0);
  Alcotest.(check bool) "mask[0, P-1] = -inf" true (Float.is_infinite (get 0 (p - 1)) && get 0 (p - 1) < 0.0);
  Alcotest.(check bool) "mask[0, P] = -inf" true (Float.is_infinite (get 0 p) && get 0 p < 0.0);
  Alcotest.(check (float 0.0)) "mask[P-1, 0] = 0" 0.0 (get (p - 1) 0);
  Alcotest.(check (float 0.0)) "mask[P-1, P-1] = 0" 0.0 (get (p - 1) (p - 1));
  Alcotest.(check bool) "mask[P-1, P] = -inf" true (Float.is_infinite (get (p - 1) p) && get (p - 1) p < 0.0);
  (* Canvas positions P..P+C-1 attend to full prefix + all canvas tokens *)
  Alcotest.(check (float 0.0)) "mask[P, 0] = 0" 0.0 (get p 0);
  Alcotest.(check (float 0.0)) "mask[P, P-1] = 0" 0.0 (get p (p - 1));
  Alcotest.(check (float 0.0)) "mask[P+5, P+200] = 0" 0.0 (get (p + 5) (p + 200));
  Alcotest.(check (float 0.0)) "mask[P+C-1, P+C-1] = 0" 0.0 (get (total - 1) (total - 1));
  (* Edge case: P=0 gives all-zero bidirectional mask *)
  let canvas_only = Attention.build_dual_mask ~prefix_len:0 ~canvas_len:c () in
  assert_shape "canvas-only mask shape" [ c; c ] canvas_only;
  Alcotest.(check (float 0.0))
    "canvas-only mask is all zero"
    0.0
    (Tensor.abs canvas_only |> Tensor.maximum |> Tensor.to_float0_exn)

let test_dual_mode_attention_causality_and_bidirectionality () =
  let cfg = Config.default in
  let p = 16 in
  let c = cfg.canvas_len in
  let total = p + c in
  let rope = Rope.of_config ~max_seq_len:total cfg in
  let vs = Var_store.create ~name:"dual_attn_test" () in
  let attn = Attention.create vs cfg in
  let x = Tensor.randn ~kind:(T Float) [ 2; total; cfg.d_model ] in
  let y_base = Attention.forward_dual attn ~rope ~prefix_len:p ~canvas_len:c x in
  assert_shape "dual attn output shape" [ 2; total; cfg.d_model ] y_base;
  assert_no_nan_or_inf "dual attn output" y_base;
  (* Mutating canvas token P+200 MUST change logits at P+5 (bidirectional),
     and MUST NOT change logits at prefix positions 0 or P-1 *)
  let x_canvas_mut = mutate_position x ~pos:(p + 200) in
  let y_canvas_mut =
    Attention.forward_dual attn ~rope ~prefix_len:p ~canvas_len:c x_canvas_mut
  in
  assert_no_nan_or_inf "dual attn canvas-mutated output" y_canvas_mut;
  let diff_p_plus_5 = max_diff_at_pos y_canvas_mut y_base ~pos:(p + 5) in
  Alcotest.(check bool)
    "mutating canvas P+200 changes logits at P+5"
    true
    (diff_p_plus_5 > 1e-4);
  Alcotest.(check (float 1e-6))
    "mutating canvas P+200 does not change prefix pos 0"
    0.0
    (max_diff_at_pos y_canvas_mut y_base ~pos:0);
  Alcotest.(check (float 1e-6))
    "mutating canvas P+200 does not change prefix pos P-1"
    0.0
    (max_diff_at_pos y_canvas_mut y_base ~pos:(p - 1));
  (* Mutating prefix token P-1 MUST NOT change logits at 0 (causal),
     and MUST change canvas logits at P+5 *)
  let x_prefix_mut = mutate_position x ~pos:(p - 1) in
  let y_prefix_mut =
    Attention.forward_dual attn ~rope ~prefix_len:p ~canvas_len:c x_prefix_mut
  in
  assert_no_nan_or_inf "dual attn prefix-mutated output" y_prefix_mut;
  Alcotest.(check (float 1e-6))
    "mutating prefix P-1 does not change logits at 0"
    0.0
    (max_diff_at_pos y_prefix_mut y_base ~pos:0);
  let diff_canvas_from_prefix = max_diff_at_pos y_prefix_mut y_base ~pos:(p + 5) in
  Alcotest.(check bool)
    "mutating prefix P-1 changes canvas logits at P+5"
    true
    (diff_canvas_from_prefix > 1e-4)

let test_block_dual_mode_mask () =
  let cfg = Config.default in
  let p = 16 in
  let c = cfg.canvas_len in
  let total = p + c in
  let rope = Rope.of_config ~max_seq_len:total cfg in
  let mask = Attention.build_dual_mask ~prefix_len:p ~canvas_len:c () in
  let vs = Var_store.create ~name:"dual_block_test" () in
  let block = Block.create vs cfg in
  let x = Tensor.randn ~kind:(T Float) [ 2; total; cfg.d_model ] in
  let y_base = Block.forward ~attn_mask:mask block ~rope x in
  assert_shape "dual block output shape" [ 2; total; cfg.d_model ] y_base;
  assert_no_nan_or_inf "dual block output" y_base;
  let y_canvas_mut =
    Block.forward ~attn_mask:mask block ~rope (mutate_position x ~pos:(p + 200))
  in
  Alcotest.(check bool)
    "block: mutating canvas P+200 changes logits at P+5"
    true
    (max_diff_at_pos y_canvas_mut y_base ~pos:(p + 5) > 1e-4);
  let y_prefix_mut =
    Block.forward ~attn_mask:mask block ~rope (mutate_position x ~pos:(p - 1))
  in
  Alcotest.(check (float 1e-6))
    "block: mutating prefix P-1 does not change logits at 0"
    0.0
    (max_diff_at_pos y_prefix_mut y_base ~pos:0)

let () =
  Alcotest.run
    "diffusion-gemma-ocaml"
    [ ( "config"
      , [ Alcotest.test_case "default hyperparameters" `Quick test_config_defaults ] )
    ; ( "rope"
      , [ Alcotest.test_case
            "shapes, norm preservation, relative position, NaN-free"
            `Quick
            test_rope_shapes_norm_and_relative_pos
        ] )
    ; ( "attention"
      , [ Alcotest.test_case "dual-mode mask structure" `Quick test_dual_mask_structure
        ; Alcotest.test_case
            "dual-mode bidirectional canvas and causal prefix"
            `Quick
            test_dual_mode_attention_causality_and_bidirectionality
        ] )
    ; ( "block"
      , [ Alcotest.test_case "RMSNorm" `Quick test_rms_norm
        ; Alcotest.test_case "SwiGLU MLP" `Quick test_swiglu_mlp
        ; Alcotest.test_case "Transformer block" `Quick test_transformer_block
        ; Alcotest.test_case "Transformer block with dual-mode mask" `Quick test_block_dual_mode_mask
        ; Alcotest.test_case "4-layer Transformer stack" `Quick test_transformer_stack
        ] )
    ]
