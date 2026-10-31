"""
WatchNet — Distributable ZIP Packager for Sharing with Teammates / Other Laptops.

Creates clean, self-contained project zip files:
1. watchnet-release.zip (~115 MB): Complete portable system with all models,
   test clips, database, frontend source + dist, backend, launchers, evidence photos,
   and setup guides. Excludes node_modules, venvs, and 950MB of historical session video recordings.
2. watchnet-full-with-videos.zip (~1050 MB): Includes everything above plus all 53
   historical recorded session MP4 clips in data/evidence/videos/.
"""
import os
import sys
import time
import zipfile
from pathlib import Path

# Directories to exclude
EXCLUDE_DIRS = {
    'node_modules',
    'venv',
    '.venv',
    'env',
    '__pycache__',
    '.git',
    '.pytest_cache',
    'backups',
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

def create_archive(source_dir: Path, output_zip: Path, include_evidence_videos: bool = False):
    source_path = source_dir.resolve()
    output_path = output_zip.resolve()
    
    label = "COMPLETE (with historical session videos)" if include_evidence_videos else "PORTABLE RELEASE (recommended for sharing)"
    print(f"\n=======================================================")
    print(f"Creating WatchNet {label} Archive...")
    print(f"Source: {source_path}")
    print(f"Output: {output_path}")
    print(f"=======================================================")
    
    start_t = time.time()
    file_count = 0
    total_uncompressed = 0
    
    with zipfile.ZipFile(output_path, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zipf:
        # Ensure empty directories like data/uploads and data/evidence/videos exist in zip
        zipf.writestr("watchnet-app/data/uploads/.gitkeep", "")
        if not include_evidence_videos:
            zipf.writestr("watchnet-app/data/evidence/videos/.gitkeep", "")
            
        for root, dirs, files in os.walk(source_path):
            # Prune excluded directories
            dirs[:] = [d for d in dirs if d not in EXCLUDE_DIRS]
            
            for f in files:
                # Never include zip files in a zip
                if f.endswith('.zip') or f in EXCLUDE_EXTS:
                    continue
                if Path(f).suffix.lower() in EXCLUDE_EXTS:
                    continue
                
                full_path = Path(root) / f
                rel_path = full_path.relative_to(source_path)
                
                # Check if this is an evidence video
                is_ev_video = ('data' in rel_path.parts and 
                               'evidence' in rel_path.parts and 
                               'videos' in rel_path.parts and 
                               f.lower().endswith('.mp4'))
                
                if is_ev_video and not include_evidence_videos:
                    continue
                    
                # Store pre-compressed binaries without wasting time recompressing
                ext = full_path.suffix.lower()
                is_precompressed = ext in ('.mp4', '.jpg', '.jpeg', '.png', '.pt')
                
                compress_mode = zipfile.ZIP_STORED if is_precompressed else zipfile.ZIP_DEFLATED
                
                arcname = Path("watchnet-app") / rel_path
                file_size = full_path.stat().st_size
                total_uncompressed += file_size
                file_count += 1
                
                zipf.write(full_path, arcname, compress_type=compress_mode)
                
    elapsed = time.time() - start_t
    zip_size = output_path.stat().st_size
    
    print(f"Packaging complete in {elapsed:.1f}s!")
    print(f"Files included:      {file_count}")
    print(f"Uncompressed size:   {total_uncompressed / (1024*1024):.2f} MB")
    print(f"Final ZIP size:      {zip_size / (1024*1024):.2f} MB")
    print(f"ZIP path:            {output_path}")

def main():
    root_dir = Path(__file__).resolve().parent.parent
    scratch_dir = root_dir.parent
    
    # 1. Output paths
    portable_zip = scratch_dir / "watchnet-release.zip"
    full_zip = scratch_dir / "watchnet-full-with-videos.zip"
    
    # 2. Package recommended portable release
    create_archive(root_dir, portable_zip, include_evidence_videos=False)
    
    # 3. Package complete archive with all session videos
    create_archive(root_dir, full_zip, include_evidence_videos=True)
    
    print("\n=======================================================")
    print("SUCCESS: Both WatchNet zip packages created successfully!")
    print(f"1. Recommended for sharing (115 MB): {portable_zip}")
    print(f"2. Full historical archive (1.05 GB): {full_zip}")
    print("=======================================================")

if __name__ == '__main__':
    main()
