import os
import subprocess

def check_lib_path():
    # Identify which libstdc++ the current process is using
    pid = os.getpid()
    try:
        with open(f"/proc/{pid}/maps", "r") as f:
            for line in f:
                if "libstdc++.so.6" in line:
                    path = line.split()[-1]
                    print(f"[*] Currently loaded libstdc++: {path}")
                    return path
    except Exception as e:
        print(f"[!] Could not read process maps: {e}")
    return None

def verify_glibcxx(path):
    if not path: return
    # Check if the specific version exists in the loaded library
    print(f"[*] Checking {path} for GLIBCXX_3.4.29...")
    cmd = f"strings {path} | grep GLIBCXX_3.4.29"
    result = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    
    if "GLIBCXX_3.4.29" in result.stdout:
        print("[SUCCESS] GLIBCXX_3.4.29 found!")
    else:
        print("[FAILURE] GLIBCXX_3.4.29 NOT found in this library.")

if __name__ == "__main__":
    loaded_path = check_lib_path()
    verify_glibcxx(loaded_path)
