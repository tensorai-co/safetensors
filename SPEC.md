# Format rules

The rules this crate enforces. Each has tests named after it in
[`tests/spec.rs`](tests/spec.rs).

```text
┌──────────────┬─────────────────────────┬──────────────────────────┐
│ 8 bytes      │ N bytes                 │ rest of the file         │
│ N, as u64 LE │ JSON header, UTF-8      │ tensor data, no gaps     │
└──────────────┴─────────────────────────┴──────────────────────────┘
```

```json
{
  "__metadata__": { "format": "pt" },
  "weight": { "dtype": "F32", "shape": [2, 2], "data_offsets": [0, 16] }
}
```

Offsets count from the start of the data section, not the start of the file.

## Sources

The [official sources](https://github.com/safetensors/safetensors) do not fully
agree. They are used in this order, as of commit `8265111`:

1. **README:** the "Format" section of the official README.
2. **Schema:** `docs/safetensors.schema.json`.
3. **Code:** the official Rust implementation, where the others say nothing.

Dtype names are the exception. They come from the code, because the README has
no full list and the schema's pattern misses `BOOL`, `C64`, `F4` and the `F6`
types.

## Rules

| ID | Rule | Source |
|---|---|---|
| H1 | The file has at least 8 bytes | README |
| H2 | `N` is an unsigned little-endian 64-bit integer | README |
| H3 | `N` is at most 100,000,000 | README, code |
| H4 | The header fits inside the file | code |
| H5 | The header is valid UTF-8 | README |
| H6 | The first header byte is `{` | README |
| H7 | Padding after the JSON is spaces (`0x20`) only | README |
| H8 | No duplicate keys, including escaped spellings such as `\u0061` for `a` | README |
| M1 | `__metadata__` is optional and maps strings to strings | README |
| T1 | A tensor is an object with exactly `dtype`, `shape` and `data_offsets` | schema |
| T2 | `dtype` is a known name, and case matters | code |
| T3 | Integers are from 0 to 2^48 - 1 | schema |
| T4 | `END - BEGIN` equals the element count times the dtype size | README |
| T5 | Size arithmetic must not overflow, even when another dimension is 0 | code |
| T6 | A sub-byte tensor fills a whole number of bytes | code |
| T7 | Shape `[]` is a scalar, and a 0 dimension means no data. Both are valid | README |
| D1 | Tensors cover the data section with no gaps or overlaps | README |
| D2 | The file ends where the last tensor ends | README, code |
| D3 | Data is little-endian and row-major, with no strides | README |
| D4 | Values are not checked. NaN and infinity are allowed | README |

H3 and H4 are checked before memory is allocated for the header.

Alignment is not a rule. The writer starts the data on an 8-byte boundary, but
many published files do not, including GPT-2.

## Reference mode

`Conformance::Reference` accepts what the official Rust implementation accepts.
These are the known differences:

| Header contains | `Spec` rejects it under |
|---|---|
| Whitespace before `{` | H6 |
| A newline, tab or carriage return as padding | H7 |
| `"__metadata__": null`, which some MLX tools write | M1 |
| An unknown field in a tensor | T1 |
| A tensor written as an array | T1 |
| `dtype` written as an object, such as `{"U8": null}` | T1 |
| An integer above 2^48 - 1 | T3 |

The published official release 0.8 is looser than its current source. It also
accepts duplicate keys (H8) and some overflowing shapes (T5). `Reference`
follows the current source and rejects both.

## Writing

Files match the official writer's byte for byte:

- Tensors are sorted by dtype, last variant of `Dtype` first, then by name.
- Metadata comes first, sorted by key, and is left out if empty.
- The header is padded with spaces to a multiple of 8 bytes.

## Split models

`model.safetensors.index.json` is not part of the format. It is a convention
from Hugging Face Transformers, where `weight_map` maps each tensor's name to
the file that holds it. `Checkpoint` requires that:

- file names are plain names of files beside the index
- every tensor is in the file that the index names
- every tensor in those files is in the index
- no two files hold a tensor with the same name
