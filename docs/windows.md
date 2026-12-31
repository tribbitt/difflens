# Windows

DiffLens does not run on Windows yet. This list comes from reading the code at `9acf932`. Nothing was tested on Windows. The line of
each problem moves, so search for the name.

Until then, the installer for Linux may work in WSL. That was not tested either.

## Must be fixed first

| Where | Problem | Planned fix |
| --- | --- | --- |
| `remote/leases.py`, `_pid_is_alive`, `_process_start_token` | `os.kill(pid, 0)` sends Ctrl+C on Windows and does not check anything. There is no `ps`. | `OpenProcess`, `GetExitCodeProcess` and `GetProcessTimes` with `ctypes`. |
| `jobs.py`, cancel | There is no `os.killpg`, and a stopped worker cannot free its GPU lease. | `taskkill /T /F`, then free the leases of that run before the status is saved. |
| `storage.py`, `remote/leases.py` | `fcntl` is missing, so nothing is locked. | `msvcrt.locking` on byte 0, with short waits. |
| `storage.py`, `remote/ssh.py`, `remote/leases.py`, `engine/diff_engine.py` | `os.replace` and `unlink` fail while another process reads the file. | Try again for up to 1 s, on Windows only. |
| `specs.py`, `parse_model_ref` | Shared folders (`\\server\share`) and `@revision` after a drive path are read wrong. | See a drive or a share as a local path before all other rules. |

## Paths

The rule for the page: every local path that the server sends has forward slashes, `C:/models/a`. The fields take both kinds.

| Where | Problem | Planned fix |
| --- | --- | --- |
| `model_catalog.py`, `input_files.py`, `specs.py`, `results_diff.py`, `remote/ssh.py` | `str(path)` gives backslashes. | `Path.as_posix()`. |
| `api.py`, `model_catalog.py`, browse | `/` means the current drive, not all drives. | List the drives for `/`. The parent of `C:/` is that list. |
| `web/core.js`, `web/model_picker.js`, `web/file_picker.js`, `web/launcher.js`, `web/run_view.js` | They split on `/` only, and read a drive as an unknown path. "Copy as path" adds double quotes. | One `slashes(text)` helper, one check for a top folder, and remove the quotes. |
| `web/explainer.js`, `failedSide`, `preflight.py`, the base of a LoRA | They compare paths as text. | Compare with all slashes the same. |
| `model_catalog.py` | Hidden folders have an attribute and not a dot, and upper and lower case are the same. | Read the attribute, and use `os.path.normcase`. |

## Processes, text, and the GPU

| Where | Problem | Planned fix |
| --- | --- | --- |
| `jobs.py`, start | `start_new_session` does nothing, and a console window would show. | `CREATE_NEW_PROCESS_GROUP` and `CREATE_NO_WINDOW`. |
| Each `ssh` and `nvidia-smi` | A console window shows for a moment, and the text is read as cp1252. | `CREATE_NO_WINDOW` and `encoding="utf-8"`. |
| `cli.py` | Text such as "→" stops the command when the output goes to a file. | Set stdout and stderr to UTF-8 at the start. |
| `preflight.py`, `engine/loader.py` | `nvidia-smi.exe` can be outside of PATH, and CUDA without a driver can raise an error. | Look in the NVIDIA folder, and use the CPU after an error. |

## Window and installer

- `app_install.py` needs a shortcut in the Start menu that starts `pythonw.exe -m difflens.desktop`, and an `.ico` file. Under `pythonw.exe`,
  `sys.stdout` is `None`, so the app must open a log file first.
- `desktop.py` must say when the WebView2 Runtime is missing, and use the browser. pywebview would use Internet Explorer.
- `install.ps1` can do what `install.sh` does: `uv tool install` works the same.
- Classic scrollbars take 15 px. Test the page with them at 1440 and 480 px wide. Put Segoe UI and Cascadia Mono first in `web/tokens.css`.

## Tests

Some tests use `chmod`, `#!/bin/sh` scripts, or symbolic links, which need developer mode on Windows. Run the suite on `windows-latest`.
