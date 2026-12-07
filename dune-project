(lang dune 3.11)

(name diffusion-gemma-ocaml)

(generate_opam_files true)

(package
 (name diffusion-gemma-ocaml)
 (synopsis "Diffusion Gemma in OCaml with LibTorch")
 (depends
  (ocaml (>= 5.1.0))
  torch
  (alcotest :with-test)))
