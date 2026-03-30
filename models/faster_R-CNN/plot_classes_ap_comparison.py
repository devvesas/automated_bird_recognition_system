"""
Plot Per-Class AP Comparison for Fine-Tune Strategy Evaluation
Reads classes_ap.txt and creates a color-coded comparison table
"""

import re
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np


def parse_classes_ap_file(filepath):
    """Parse the classes_ap.txt file to extract per-class AP for each case"""
    
    with open(filepath, 'r', encoding='utf-8') as f:
        content = f.read()
    
    # Split by case sections
    cases = re.split(r'={80,}\nRunning (Case\d+):.*?\n={80,}\n', content)
    
    # Remove empty first element
    cases = cases[1:]
    
    # Parse case data
    case_data = {}
    weight_names = {
        'Case1': 'Single Unfrozen',
        'Case2': 'Single Frozen',
        'Case3': 'Stage-2',
        'Case4': 'Stage-2 Fixed LR',
        'Case5': 'Single Freeze2',
        'Case6': 'Stage-2 Freeze2'
    }
    
    for i in range(0, len(cases), 2):
        case_name = cases[i]
        case_content = cases[i + 1]
        
        # Parse the table
        lines = case_content.strip().split('\n')
        
        # Skip header lines
        data_lines = [line for line in lines if line.startswith('|') and 'category' not in line.lower() and ':---' not in line]
        
        class_ap = {}
        
        for line in data_lines:
            # Split by |
            parts = [p.strip() for p in line.split('|') if p.strip()]
            
            # Process in pairs (category, AP)
            for j in range(0, len(parts), 2):
                if j + 1 < len(parts):
                    category = parts[j]
                    ap_str = parts[j + 1]
                    
                    if category and ap_str and category != 'category':
                        try:
                            ap_value = float(ap_str)
                            class_ap[category] = ap_value
                        except ValueError:
                            pass
        
        case_data[case_name] = class_ap
    
    return case_data, weight_names


def get_rank_color(rank, total=6):
    """Get color based on rank (0=best, 5=worst for 6 items)"""
    if rank == 0:  # Best
        return '#66BB6A'  # Medium green (readable text)
    elif rank == 1:  # Second best
        return '#C8E6C9'  # Very light green
    elif rank == 2:  # Third
        return '#E8F5E9'  # Very very light green
    elif rank == 3:  # Fourth
        return '#FFF59D'  # Light yellow
    elif rank == 4:  # Fifth
        return '#FFE082'  # Light orange
    else:  # Worst (rank 5)
        return '#EF5350'  # Medium red (readable text)


def create_class_ap_comparison_table(case_data, weight_names, output_path):
    """Create comparison table for per-class AP across different weights"""
    
    print("Creating per-class AP comparison table...")
    
    # Get all unique classes (from Case1)
    all_classes = sorted(case_data['Case1'].keys())
    
    case_order = ['Case1', 'Case2', 'Case3', 'Case4', 'Case5', 'Case6']
    
    # Prepare table data
    table_data = []
    colors = []
    
    # Track points: 1st=6, 2nd=5, 3rd=4, 4th=3, 5th=2, 6th=1
    points_per_case = {case: 0 for case in case_order}
    points_map = {0: 6, 1: 5, 2: 4, 3: 3, 4: 2, 5: 1}  # rank -> points
    
    for class_name in all_classes:
        row_data = [class_name]
        row_colors = ['#F0F0F0']  # Category column color
        
        # Get AP values for this class across all cases
        values = []
        for case in case_order:
            ap_value = case_data[case].get(class_name, 0.0)
            values.append(ap_value)
            row_data.append(f"{ap_value:.2f}")
        
        # Rank values (higher is better)
        sorted_indices = sorted(range(len(values)), key=lambda i: values[i], reverse=True)
        ranks = [0] * len(values)
        for rank, idx in enumerate(sorted_indices):
            ranks[idx] = rank
            # Accumulate points
            points_per_case[case_order[idx]] += points_map[rank]
        
        # Apply colors based on ranks
        for rank in ranks:
            row_colors.append(get_rank_color(rank))
        
        table_data.append(row_data)
        colors.append(row_colors)
    
    # Add total points row
    points_row = ['TOTAL POINTS']
    points_colors = ['#F0F0F0']  # Same as other category cells
    points_values = [points_per_case[case] for case in case_order]
    
    # Rank points (higher is better)
    sorted_indices = sorted(range(len(points_values)), key=lambda i: points_values[i], reverse=True)
    points_ranks = [0] * len(points_values)
    for rank, idx in enumerate(sorted_indices):
        points_ranks[idx] = rank
    
    # Apply colors based on ranks
    for i, points in enumerate(points_values):
        points_row.append(str(points))
        points_colors.append(get_rank_color(points_ranks[i]))
    
    table_data.append(points_row)
    colors.append(points_colors)
    
    # Create figure with appropriate size (including points row)
    num_rows = len(table_data)  # This now includes the points row
    fig_height = max(10, num_rows * 0.35 + 2)
    fig, ax = plt.subplots(figsize=(14, fig_height))
    ax.axis('tight')
    ax.axis('off')
    
    # Create headers
    headers = ['Category'] + [weight_names[case] for case in case_order]
    
    # Create table
    table = ax.table(cellText=table_data,
                    colLabels=headers,
                    cellLoc='center',
                    loc='center',
                    bbox=[0, 0, 1, 1])
    
    # Style header
    for i in range(len(headers)):
        cell = table[(0, i)]
        cell.set_facecolor('#4A90E2')
        cell.set_text_props(weight='bold', color='white', size=11)
        cell.set_height(0.05)
    
    # Apply colors and styling to data cells
    for row_idx in range(num_rows):
        for col_idx in range(len(headers)):
            cell = table[(row_idx + 1, col_idx)]
            cell.set_facecolor(colors[row_idx][col_idx])
            cell.set_height(0.04)  # Same height for all rows
            
            # Check if this is the total points row (last row)
            is_total_row = (row_idx == num_rows - 1)
            
            if col_idx == 0:  # Category/Label name
                cell.set_text_props(weight='bold', size=9, ha='left')
            else:  # AP values or points
                cell.set_text_props(size=9)
                # Make text color appropriate for background
                bg_color = colors[row_idx][col_idx]
                if bg_color in ['#FFF59D', '#C8E6C9', '#E8F5E9', '#FFE082']:  # Light colors
                    cell.set_text_props(color='#000000')
                elif bg_color == '#66BB6A':  # Medium green (best)
                    cell.set_text_props(color='#FFFFFF', weight='bold')
                elif bg_color == '#EF5350':  # Medium red (worst)
                    cell.set_text_props(color='#FFFFFF')
    
    # Adjust column widths
    table.auto_set_column_width(col=list(range(len(headers))))
    
    # Add title
    title_text = 'Fine-Tune Strategy Per-Class AP Comparison'
    subtitle_text = 'Color: Green(1st), Lt.Green(2nd), VLt.Green(3rd), Yellow(4th), Orange(5th), Red(6th) | Pts: 1st=6, 2nd=5, 3rd=4, 4th=3, 5th=2, 6th=1'
    plt.suptitle(title_text, fontsize=14, fontweight='bold', y=0.98)
    plt.title(subtitle_text, fontsize=9, style='italic', pad=10)
    
    # Save figure
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    
    print(f"✓ Saved per-class AP comparison table to: {output_path}")
    
    # Print summary statistics
    print("\nSummary Statistics:")
    print("=" * 80)
    for case in case_order:
        aps = list(case_data[case].values())
        mean_ap = np.mean(aps)
        pts = points_per_case[case]
        print(f"{weight_names[case]:25s}: Mean AP = {mean_ap:.2f} | Total Points = {pts}")
    print("=" * 80)
    
    # Print winner
    winner_case = max(points_per_case, key=points_per_case.get)
    print(f"\n🏆 Winner: {weight_names[winner_case]} with {points_per_case[winner_case]} points")
    print("=" * 80)


def main():
    """Main execution"""
    # Setup paths
    script_dir = Path(__file__).parent
    input_file = script_dir / 'classes_ap.txt'
    output_file = script_dir / 'fine_tune_strategy_classes_ap_comparison.png'
    
    # Check if input file exists
    if not input_file.exists():
        print(f"❌ Error: Input file not found: {input_file}")
        print("Please make sure classes_ap.txt exists in the same directory as this script.")
        return False
    
    # Parse data
    print(f"Reading data from: {input_file}")
    case_data, weight_names = parse_classes_ap_file(input_file)
    
    # Verify we have all 6 cases
    if len(case_data) != 6:
        print(f"❌ Error: Expected 6 cases, found {len(case_data)}")
        return False
    
    print(f"Found {len(case_data)} cases with {len(case_data['Case1'])} classes each")
    
    # Create comparison table
    create_class_ap_comparison_table(case_data, weight_names, output_file)
    
    print("\n✓ Done!")
    return True


if __name__ == '__main__':
    import sys
    success = main()
    sys.exit(0 if success else 1)
