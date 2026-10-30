import os
import zipfile
import sys
from pathlib import Path

# Directories to exclude completely
EXCLUDE_DIRS = {
    'node_modules',
    'venv',
    '.venv',
    'env',
    '__pycache__',
    '.git',
    '.pytest_cache',
    'dist',
    '.idea',
    '.vs',
}

# File extensions / patterns to exclude
EXCLUDE_EXTS = {
    '.pyc',
    '.pyo',
    '.pyd',
    '.DS_Store',
    'Thumbs.db',
}

def create_zip(source_dir, output_zip_path):
    source_path = Path(source_dir).resolve()
    output_path = Path(output_zip_path).resolve()
    
    print(f"Packaging project from: {source_path}")
    print(f"Output archive: {output_path}")
    
    file_count = 0
    total_uncompressed_bytes = 0
    
    with zipfile.ZipFile(output_path, 'w', zipfile.ZIP_DEFLATED) as zipf:
        for root, dirs, files in os.walk(source_path):
            # Prune excluded directories in-place
            dirs[:] = [d for d in dirs if d not in EXCLUDE_DIRS]
            
            for file in files:
                # Skip the zip file itself if placed inside source_dir
                if file.endswith('.zip') or file in EXCLUDE_EXTS:
                    continue
                file_ext = Path(file).suffix.lower()
                if file_ext in EXCLUDE_EXTS:
                    continue
                
                full_path = Path(root) / file
                rel_path = full_path.relative_to(source_path)
                
                # Add to zip
                file_size = full_path.stat().st_size
                total_uncompressed_bytes += file_size
                file_count += 1
                
                # Prefix with 'watchnet-app/' so it unzips into its own folder cleanly
                arcname = Path("watchnet-app") / rel_path
                zipf.write(full_path, arcname)
    
    compressed_bytes = output_path.stat().st_size
    print(f"\nDone! Successfully packaged {file_count} files.")
    print(f"Uncompressed size: {total_uncompressed_bytes / (1024*1024):.2f} MB")
    print(f"Zip file size: {compressed_bytes / (1024*1024):.2f} MB")
    print(f"Saved at: {output_path}")

if __name__ == '__main__':
    source = r"C:\Users\HP\.gemini\antigravity\scratch\watchnet-app"
    out = r"C:\Users\HP\.gemini\antigravity\scratch\watchnet-team-release.zip"
    create_zip(source, out)
