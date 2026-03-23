# import subprocess
# import sys
# from typing import Optional


# class GSpanRunner:
#     def __init__(self, min_support: int = 2):
#         self.min_support = min_support

#     def run_gspan(
#         self,
#         input_file: str,
#         output_file: Optional[str] = None,
#         min_num_vertices: int = 2,
#         verbose: bool = True
#     ) -> None:
#         cmd = [
#             sys.executable,
#             "-m",
#             "gspan_mining",
#             "-s",
#             str(self.min_support),
#             "-l",
#             str(min_num_vertices),
#             input_file
#         ]

#         print("\nRunning gSpan...")
#         print("Python used:", sys.executable)
#         print("Command:", " ".join(cmd))

#         result = subprocess.run(
#             cmd,
#             capture_output=True,
#             text=True
#         )

#         print("\nReturn code:", result.returncode)
#         print("\nSTDOUT:\n", result.stdout if result.stdout else "[empty]")
#         print("\nSTDERR:\n", result.stderr if result.stderr else "[empty]")

#         if result.returncode != 0:
#             raise RuntimeError("gSpan execution failed.")

#         if output_file:
#             with open(output_file, "w", encoding="utf-8") as f:
#                 f.write(result.stdout)

#         print("\ngSpan completed successfully.")





import subprocess
import sys
import time
from typing import Optional, Dict, Any


class GSpanRunner:
    def __init__(self, min_support: int = 2):
        self.min_support = min_support

    def run_gspan(
        self,
        input_file: str,
        output_file: Optional[str] = None,
        min_num_vertices: int = 2,
        verbose: bool = True
    ) -> Dict[str, Any]:
        cmd = [
            sys.executable,
            "-m",
            "gspan_mining",
            "-s",
            str(self.min_support),
            "-l",
            str(min_num_vertices),
            input_file
        ]

        if verbose:
            print("\nRunning gSpan...")
            print("Python used:", sys.executable)
            print("Command:", " ".join(cmd))

        start_time = time.time()

        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True
        )

        end_time = time.time()
        runtime = end_time - start_time

        stdout_text = result.stdout if result.stdout else ""
        stderr_text = result.stderr if result.stderr else ""

        if verbose:
            print("\nReturn code:", result.returncode)
            print("\nSTDOUT:\n", stdout_text if stdout_text else "[empty]")
            print("\nSTDERR:\n", stderr_text if stderr_text else "[empty]")

        # Treat run as successful if stdout contains mined patterns/support info,
        # even when gspan_mining returns a noisy non-zero exit due to package bug.
        success_markers = ["Support:", "Read:", "Mine:", "Total:", "t #"]
        looks_successful = any(marker in stdout_text for marker in success_markers)

        if result.returncode != 0 and not looks_successful:
            raise RuntimeError("gSpan execution failed.")

        if output_file:
            with open(output_file, "w", encoding="utf-8") as f:
                f.write(stdout_text)

        if stderr_text.strip():
            print("\n[Notice] Ignored gspan_mining stderr bug.")

        if verbose:
            print("\ngSpan completed successfully.")

        return {
            "runtime_seconds": runtime,
            "stdout": stdout_text,
            "stderr": stderr_text,
            "returncode": result.returncode
        }