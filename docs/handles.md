# Large results and handles

When a tool, an MCP server or a web page returns something large, sheath writes it to disk and gives
the model a summary in its place. The saved result is called a **handle**. This is the summary of a
table with 480,000 rows:

```json
{ "id": "h1", "kind": "dataframe", "path": "handles/h1.parquet",
  "source": "tool:query_sales", "bytes": 18402211,
  "preview": "date,units,revenue\n2025-01-01,12,840.0\n... (5 of 480000 rows)",
  "schema": {"date": "datetime64[us]", "units": "int64", "revenue": "float64"},
  "n_rows": 480000, "n_cols": 3 }
```

That is about 200 tokens for 18 MB. The model works with the data by writing a script, which opens it
with `load("h1")` and can store new data with `save("eu_sales", data)`. What the script saves is a
handle too. The model gets back only what the script prints or returns.

## What becomes a handle

A successful result from one of your tools or an MCP server reaches the model as text only up to `spill_threshold_bytes` (8,192). Anything larger becomes a handle, whatever its Python type:

| The tool returns | Stored as |
|---|---|
| DataFrame (always a handle, even a small one), Series, pandas index or extension array, 1-D, 2-D or structured NumPy array | `dataframe` (Parquet). An array has no column names, so its columns are `value`, or `"0"`, `"1"`, … |
| dict, list, tuple, set, dataclass, named tuple, Pydantic model, generator or other iterator, larger-dimensional array, and any nesting of these | `json`. MCP text that holds a JSON object or list is stored as JSON too |
| str | `text` |
| bytes, and MCP data that is not an image | `binary` |
| anything else | what its `to_dict()` gives, else its `.text`, else `str()` |

An image goes to the model as an image, at any size.

## What can change on the way

When a value was converted, the handle's `note` says how; a small converted result carries it as a last line, `[note: …]`.

- Inside JSON, dates become ISO 8601 text; `Decimal`, `UUID`, paths and complex numbers become text; bytes become base64 text; and dict keys become strings.
- Pydantic writes its own models, so its exclusions and serializers apply, and fields that only a subclass declares are left out.
- A frame that Parquet cannot hold (a column of mixed types, duplicate column names, over 100,000 columns) is stored as JSON, and the note says how to rebuild it, usually `pd.DataFrame(**load(id))`.
- Parquet gives nested values in a column one type: the lists `[1, 2.5]` and `[3]` come back as floats, and of the dicts `{"a": 1}` and `{"b": "x"}` each comes back with both keys, the missing one `None`. No note mentions this.
- A value that contains itself, or is nested more than 100 levels deep, has a marker in that place.

A value that cannot be converted at all, such as a generator that raises partway, gives the model `Error: <tool> returned a <type> that could not be read.`

## Previews and summaries

A JSON or text handle's preview holds up to 2,000 characters whole; of a longer value it holds the first and last 1,000, with a count of the bytes left out. A dataframe's holds its first 5 rows, cut at 800 characters. A summary is at most 4,000 characters of JSON: long source and note texts are cut first, then columns are dropped from the end (`schema_omitted` counts them) and the preview is shortened. `inspect_handle` shows more.

## In `run_python`

`save(id, obj)`, `emit(obj)` and a script's last expression convert the same types, and `load(id)` gives the converted value back; bytes are saved as base64 text, but a small emitted bytes value is shown as `b'...'`. A small DataFrame that is emitted comes back as row records and a larger one as a handle, so no row is lost. When a script prints more than `sandbox.max_output_bytes` (10,000) to `stdout` or `stderr`, the model sees the first and last halves, the whole stream becomes a text handle, and the text ends with `[sheath: full stdout saved as h4]`.

## Limits

A result over `max_spill_bytes` (100 MiB; for a frame, its size in memory counts too) is not stored. The model gets

```text
Error: query_sales returned more than the 104857600-byte limit (max_spill_bytes). Ask for a smaller page or add a filter, then call it again.
```

and the host gets a [warning](conversations.md#incomplete-runs-and-warnings). A generator is stopped at the limit, but only between items. Saved script output is cut to the same limit, and its handle's note says so; `max_spill_bytes = 0` discards the output that is not shown. Each result is limited, not their sum: nothing caps the disk space a workspace takes over many calls.

## Reading a handle in the host

`conv.session.store.get("h1")` returns the value, or a path for a `binary` handle. A dataframe may have been written by sandboxed code, so a separate process loads it first, and `get()` loads it only if that worked. A file that crashes that process, needs more than 4 GiB of memory, or takes over 5 seconds (plus 1 second per 50 MB on disk, 60 at most) raises an error, a `ValueError`, instead. Your thread waits meanwhile, so call `get()` from a worker thread in an async host. See [Security and confinement](security.md) for what this does not protect against.

## Known issue: a hang at exit

A program that ends within milliseconds of reading Parquet with pandas can hang while exiting. This is a pyarrow bug, seen on macOS with pyarrow 24 and Python 3.12. sheath's own reads (`load(id)`, `get()`) avoid it; a script or host that calls `pd.read_parquet(path)` itself does not. There, pass `pa.OSFile(path)` in place of the path.
