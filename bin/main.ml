open Torch

let format_shape dims =
  dims |> List.map string_of_int |> String.concat ", " |> Printf.sprintf "[%s]"

let () =
  let x = Tensor.randn ~kind:(T Float) [ 2; 256 ] in
  let w = Tensor.randn ~kind:(T Float) [ 256; 64 ] in
  let y = Tensor.mm x w in
  let shape = Tensor.shape y in
  let gc = Gc.stat () in
  Printf.printf "diffusion-gemma-ocaml v%s smoke test\n" Diffusion_gemma.version;
  Printf.printf "Input shape:  %s\n" (format_shape (Tensor.shape x));
  Printf.printf "Weight shape: %s\n" (format_shape (Tensor.shape w));
  Printf.printf "Output shape: %s\n" (format_shape shape);
  Printf.printf "GC heap_words: %d (live_words: %d)\n%!"
    gc.Gc.heap_words
    gc.Gc.live_words
