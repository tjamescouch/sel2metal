# frontend-and-data

parses `.sel` programs in ascii and unicode with exact round-trip fidelity and loads `.npz`, `.safetensors`, text, csv, and image datasets natively in C++20.

## state

- immutable AST statement and expression nodes plus embedded mathematical prelude (`acos`, `asin`, vector calculus operators, `rngunit`, `cumsum`, `roll`, `eye`)
- named `float64` tensor input map (`DataMap`)
- auto-discovered `$SEL_REPO` path and synthetic fixture directory (`build/sel_data/`)

## capabilities

- lex and parse the full `sel` language surface (`LANGUAGE.json` version 3), including horizontal whitespace glue, domain-annotated function types (`0..L -> R`, `(0..1, 0..2) -> R`), `via` solver chains, and Unicode mathematical operators
- format any AST back to canonical minimal-parenthesis ASCII (`to_ascii`) or Unicode (`to_unicode`)
- read and write `.npy`/`.npz` ZIP/DEFLATE archives and read `.safetensors` archives natively, auto-discovering companion `<stem>.safetensors`, `tensors.safetensors`, `data.safetensors`, `<stem>.npz`, `tensors.npz`, or `data.npz` files beside a `.sel` file
- load `text(path, "char"|"word")`, named `corpus(...)`, `windows(...)`, and `csv(...)` tables without external runtimes
- decode `images(dir, size, "gray"|"rgb")` folders and synthesize deterministic example fixtures (`make data`) [partial: image decoding and synthetic PNG generation use macOS `ImageIO`/`CoreGraphics` and throw `RefuseError` on `PORTABLE=1`, `CUDA=1`, and `WASM=1` builds]
- read external dataset files inside browser WebAssembly sessions when raw bytes are supplied via `options.files` [partial: browser tabs have no local disk and refuse unmounted file paths via `RefuseError`]

## interfaces

exposes:
- `parse_program(source)` -> statement list
- `to_ascii(stmts)` / `to_unicode(stmts)` -> formatted `.sel` source
- `load_data_file(path)` / `write_npz_uncompressed_destructive(path, data, narrow_f32)`
- `discover_sel_repo()` -> sibling or `$SEL_REPO` checkout path

## invariants

- `parse(to_ascii(parse(src))) == parse(src)` and `parse(to_unicode(parse(src))) == parse(src)` hold across the embedded prelude, the 5 `.sel` files in `examples/`, and every `.sel` file in `sel/examples/files/` (96 today, never fewer than 90)
- missing files, malformed CSV rows, or unavailable image decoders throw `RefuseError` naming the file or platform limitation
