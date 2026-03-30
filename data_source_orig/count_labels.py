# look for labels in a $pwd/dataset/labels/**/*.txt
# and count how many labels of each class there are
# label text example: 23 0.737990 0.636092 0.200780 0.261294
# pick only the first number of each line, that is the class id
# and count how many times each class id appears totally in all files
# and print the result to the console
# Additionally, categorize labels by source (original, flipped, jitter, cutout, flipped_cutout)

import os
from pathlib import Path
from collections import Counter
import re
import argparse

def classify_label_source(filename_no_ext):
    """
    Classify label source by filename suffix.
    - Cutout: ends with _cutout or _cutout_<n>
    - Jitter: ends with _jitter or _jitter_<n>
    - Flipped: ends with _flipped
    - Original: everything else
    """
    name_lower = filename_no_ext.lower()
    
    if re.search(r'_cutout(_\d+)?$', name_lower):
        return 'Cutout'
    if re.search(r'_jitter(_\d+)?$', name_lower):
        return 'Jitter'
    if re.search(r'_flipped$', name_lower):
        return 'Flipped'
    return 'Original'

def count_labels(show_missing=True):
    # Get the current working directory and construct the labels path
    labels_path = Path.cwd() / "labels"
    
    # Check if the path exists
    if not labels_path.exists():
        print(f"Error: Path {labels_path} does not exist")
        return
    
    # Get all subdirectories (species folders)
    species_folders = [d for d in labels_path.iterdir() if d.is_dir()]
    
    if not species_folders:
        print(f"No subdirectories found in {labels_path}")
        return
    
    # Store results for each folder
    folder_results = []
    global_target = 0
    
    # Process each species folder
    for folder in sorted(species_folders):
        # Track counts by source
        source_counters = {
            'Original': 0,
            'Flipped': 0,
            'Jitter': 0,
            'Cutout': 0
        }
        
        txt_files = list(folder.glob("*.txt"))
        
        # Special handling for Background folder - count empty files as 1 label each
        is_background = folder.name.lower() == "background"
        
        # Process each file in this folder
        for txt_file in txt_files:
            try:
                with open(txt_file, 'r') as f:
                    content = f.read().strip()
                    
                    label_count = 0
                    # If it's the Background folder and file is empty, count as 1 label (class 0)
                    if is_background and not content:
                        label_count = 1
                    else:
                        # Process non-empty files normally
                        for line in content.splitlines():
                            line = line.strip()
                            if line:  # Skip empty lines
                                parts = line.split()
                                if parts:
                                    label_count += 1
                    
                    # Classify this file's source and add its label count
                    if label_count > 0:
                        filename_no_ext = txt_file.stem
                        source = classify_label_source(filename_no_ext)
                        source_counters[source] += label_count
                        
            except Exception as e:
                print(f"Error processing {txt_file}: {e}")
        
        # Calculate total labels for this folder
        total_labels = sum(source_counters.values())
        
        if total_labels > 0:
            folder_results.append((folder.name, source_counters, total_labels))
            # Update global target
            if total_labels > global_target:
                global_target = total_labels
    
    if not folder_results:
        print("No labels found in any folder")
        return
    
    # Print results
    if show_missing:
        print(f"\nTarget (max labels across species): {global_target}\n")
        print(f"Label Count Summary by Source")
        print(f"{'='*100}")
        print(f"{'Species':<25} | {'TotalCount':>10} | {'Original':>10} | {'Flipped':>10} | {'Jitter':>10} | {'Cutout':>10} | {'MissingFromTarget':>18}")
        print(f"{'='*100}")
    else:
        print(f"\nLabel Count Summary by Source")
        print(f"{'='*85}")
        print(f"{'Species':<25} | {'TotalCount':>10} | {'Original':>10} | {'Flipped':>10} | {'Jitter':>10} | {'Cutout':>10}")
        print(f"{'='*85}")
    
    # Initialize totals
    grand_totals = {
        'TotalCount': 0,
        'Original': 0,
        'Flipped': 0,
        'Jitter': 0,
        'Cutout': 0,
        'MissingFromTarget': 0
    }
    
    # Print each folder's results
    for folder_name, source_counters, total_labels in folder_results:
        missing = global_target - total_labels
        
        if show_missing:
            print(f"{folder_name:<25} | {total_labels:>10} | {source_counters['Original']:>10} | {source_counters['Flipped']:>10} | {source_counters['Jitter']:>10} | {source_counters['Cutout']:>10} | {missing:>18}")
        else:
            print(f"{folder_name:<25} | {total_labels:>10} | {source_counters['Original']:>10} | {source_counters['Flipped']:>10} | {source_counters['Jitter']:>10} | {source_counters['Cutout']:>10}")
        
        # Update grand totals
        grand_totals['TotalCount'] += total_labels
        grand_totals['Original'] += source_counters['Original']
        grand_totals['Flipped'] += source_counters['Flipped']
        grand_totals['Jitter'] += source_counters['Jitter']
        grand_totals['Cutout'] += source_counters['Cutout']
        grand_totals['MissingFromTarget'] += missing
    
    # Print totals row
    if show_missing:
        print(f"{'='*100}")
        print(f"{'TOTAL':<25} | {grand_totals['TotalCount']:>10} | {grand_totals['Original']:>10} | {grand_totals['Flipped']:>10} | {grand_totals['Jitter']:>10} | {grand_totals['Cutout']:>10} | {grand_totals['MissingFromTarget']:>18}")
    else:
        print(f"{'='*85}")
        print(f"{'TOTAL':<25} | {grand_totals['TotalCount']:>10} | {grand_totals['Original']:>10} | {grand_totals['Flipped']:>10} | {grand_totals['Jitter']:>10} | {grand_totals['Cutout']:>10}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Count labels by source category')
    parser.add_argument('--no-missing', action='store_true', 
                        help='Exclude MissingFromTarget column from output')
    args = parser.parse_args()
    
    count_labels(show_missing=not args.no_missing)