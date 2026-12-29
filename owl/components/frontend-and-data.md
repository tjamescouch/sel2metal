# frontend-and-data

parses `.sel` programs (ascii and unicode) with 100% round-trip fidelity and loads or synthesizes `.npz`, `.safetensors`, text, csv, and image datasets without external scripting runtimes.

## state

- immutable statement and expression AST nodes (`src/ast.hpp`) plus embedded mathematical prelude (`src/prelude.hpp`, including `acos`, `asin`, vector calculus operators, and `cumsum`/`roll`/`eye`)
- `DataMap` mapping symbol names to shaped `float64` `TensorData` buffers
- auto-discovered `$SEL_REPO` path and fallback synthetic fixture directory (`build/sel_data/`)

## capabilities

- lex and parse the full `sel` language surface (`LANGUAGE.json` version 3), including horizontal whitespace glue, domain-annotated function types (`0..L -> R`, `(0..1, 0..2) -> R`), `via` chains, and unicode mathematical symbols
- pretty-print any AST to minimal-parenthesis canonical ascii (`to_ascii`) or unicode (`to_unicode`)
- read and write `.npy`/`.npz` ZIP/DEFLATE archives and read `.safetensors` companion files natively, automatically discovering `<stem>.safetensors`, `tensors.safetensors`, `data.safetensors`, `<stem>.npz`, `tensors.npz`, or `data.npz` beside a `.sel` file
- load `text(path, "char"|"word")`, named `corpus(...)`, `windows(...)`, and `csv(...)` tables natively
- decode `images(dir, size, "gray"|"rgb")` directories and deterministically synthesize all gitignored example fixtures (`make data`) [partial: `images(...)` and synthetic PNG generation require macOS `ImageIO`/`CoreGraphics` and are refused by name via `RefuseError` in `PORTABLE=1`, `CUDA=1`, and `WASM=1` builds]
- load disk files (`text`, `csv`, `npz`, `images`) in browser WebAssembly tabs [partial: browser modules have no local filesystem and refuse disk reads unless raw bytes are pre-supplied via `options.files`]

## interfaces

exposes:
- `parse_program(source)` -> `vector<StmtPtr>`
- `to_ascii(stmts)` / `to_unicode(stmts)` -> formatted `.sel` source
- `load_data_file(path)` / `write_npz_uncompressed_destructive(path, data, narrow_f32)`
- `discover_sel_repo()` -> sibling or `$SEL_REPO` path

## invariants

- `parse(to_ascii(parse(src))) == parse(src)` and `parse(to_unicode(parse(src))) == parse(src)` hold across the embedded prelude, all 95 local `.sel` files, and all 90 `.sel` files in `sel/examples/files/`
- missing files, malformed CSV rows, or unavailable image decoders raise `RefuseError` naming the file or build limitation
