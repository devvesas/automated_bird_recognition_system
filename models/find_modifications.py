import os
from datetime import datetime
from pathlib import Path


def find_modified_files(search_path, cutoff_date):
    """
    Find all files modified after a specific date.
    
    Args:
        search_path: Path to search for files
        cutoff_date: datetime object - files modified after this date will be listed
    
    Returns:
        List of tuples (file_path, modification_date)
    """
    modified_files = []
    
    # Convert to Path object
    base_path = Path(search_path)
    
    if not base_path.exists():
        print(f"Error: Path '{search_path}' does not exist!")
        return modified_files
    
    # Walk through all files recursively
    print(f"Scanning: {base_path}")
    print(f"Looking for files modified after: {cutoff_date.strftime('%d.%m.%Y %H:%M:%S')}")
    print("-" * 80)
    
    file_count = 0
    for root, dirs, files in os.walk(base_path):
        for file in files:
            file_path = Path(root) / file
            try:
                # Get modification time
                mod_time = datetime.fromtimestamp(file_path.stat().st_mtime)
                
                # Check if modified after cutoff date
                if mod_time > cutoff_date:
                    modified_files.append((str(file_path), mod_time))
                
                file_count += 1
                if file_count % 1000 == 0:
                    print(f"Scanned {file_count} files... Found {len(modified_files)} modified files so far")
                    
            except (OSError, PermissionError) as e:
                # Skip files that can't be accessed
                pass
    
    print(f"\nTotal files scanned: {file_count}")
    return modified_files


def main():
    # Configuration
    search_path = r"D:\workspace\bird_detection\models\faster_R-CNN\venv\Lib\site-packages"
    cutoff_date = datetime(2025, 11, 4, 0, 0, 0)  # 03.11.2025
    
    # Find modified files
    modified_files = find_modified_files(search_path, cutoff_date)
    
    # Sort by modification date (newest first)
    modified_files.sort(key=lambda x: x[1], reverse=True)
    
    # Display results
    print("\n" + "=" * 80)
    print(f"FOUND {len(modified_files)} FILES MODIFIED AFTER {cutoff_date.strftime('%d.%m.%Y')}")
    print("=" * 80 + "\n")
    
    if modified_files:
        for file_path, mod_time in modified_files:
            print(f"{mod_time.strftime('%Y-%m-%d %H:%M:%S')} - {file_path}")
        
        # Save to file
        output_file = "modified_files_report.txt"
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write(f"Files modified after {cutoff_date.strftime('%d.%m.%Y')}\n")
            f.write(f"Search path: {search_path}\n")
            f.write(f"Report generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write("=" * 80 + "\n\n")
            
            for file_path, mod_time in modified_files:
                f.write(f"{mod_time.strftime('%Y-%m-%d %H:%M:%S')} - {file_path}\n")
        
        print(f"\nReport saved to: {output_file}")
    else:
        print("No files found modified after the specified date.")


if __name__ == "__main__":
    main()
