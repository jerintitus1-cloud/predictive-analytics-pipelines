# scripts/cleanup_env.py
import os
import shutil

def cleanup_project_environment():
    print("--- Starting Project Workspace Cleanup Utility ---")
    
    # Target directories or files that frequently accumulate temp files
    targets = ["__pycache__", ".pytest_cache", ".DS_Store"]
    removed_count = 0
    
    # Recursively look through the current project directory
    for root, dirs, files in os.walk("."):
        # Clean up directory matches
        for d in list(dirs):
            if d in targets:
                dir_path = os.path.join(root, d)
                print(f"Removing cached folder: {dir_path}")
                shutil.rmtree(dir_path)
                dirs.remove(d)  # Don't look further down this deleted folder
                removed_count += 1
                
        # Clean up file matches
        for f in files:
            if f in targets:
                file_path = os.path.join(root, f)
                print(f"Removing temp system file: {file_path}")
                os.remove(file_path)
                removed_count += 1
                
    print(f"Cleanup complete! Removed {removed_count} temporary asset(s).")

if __name__ == "__main__":
    cleanup_project_environment()