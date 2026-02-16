"""
Script to convert ARFF files to CSV format
"""

import csv
import re
from pathlib import Path


def parse_arff(arff_file):
    """
    Parse an ARFF file and extract attributes and data.
    
    Args:
        arff_file: Path to ARFF file
        
    Returns:
        tuple: (attribute_names, data_rows)
    """
    with open(arff_file, 'r', encoding='utf-8', errors='ignore') as f:
        content = f.read()
    
    # Extract relation name (optional)
    relation_match = re.search(r'@RELATION\s+(\S+)', content, re.IGNORECASE)
    
    # Extract attributes
    attribute_pattern = r'@ATTRIBUTE\s+(\S+)\s+(.+?)(?=@ATTRIBUTE|@DATA)'
    attributes = re.findall(attribute_pattern, content, re.IGNORECASE | re.DOTALL)
    
    attribute_names = [attr[0] for attr in attributes]
    
    # Extract data section
    data_pattern = r'@DATA\s*(.*)'
    data_match = re.search(data_pattern, content, re.IGNORECASE | re.DOTALL)
    
    if not data_match:
        raise ValueError("No @DATA section found in ARFF file")
    
    data_section = data_match.group(1).strip()
    
    # Parse data rows
    data_rows = []
    for line in data_section.split('\n'):
        line = line.strip()
        if not line or line.startswith('%'):  # Skip comments and empty lines
            continue
        
        # Parse CSV-like values (handle quoted strings with commas)
        values = []
        current_value = ''
        in_quotes = False
        
        for char in line:
            if char == '"':
                in_quotes = not in_quotes
            elif char == ',' and not in_quotes:
                values.append(current_value.strip())
                current_value = ''
            else:
                current_value += char
        
        if current_value:
            values.append(current_value.strip())
        
        if values:
            data_rows.append(values)
    
    return attribute_names, data_rows


def convert_arff_to_csv(arff_file, csv_file):
    """
    Convert ARFF file to CSV format.
    
    Args:
        arff_file: Path to input ARFF file
        csv_file: Path to output CSV file
    """
    print(f"Reading ARFF file: {arff_file}")
    attribute_names, data_rows = parse_arff(arff_file)
    
    print(f"Found {len(attribute_names)} attributes and {len(data_rows)} data rows")
    
    # Write to CSV
    print(f"Writing to CSV file: {csv_file}")
    with open(csv_file, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        # Write header
        writer.writerow(attribute_names)
        # Write data
        writer.writerows(data_rows)
    
    print(f"Conversion complete! CSV file saved to: {csv_file}")


if __name__ == "__main__":
    # Input and output paths
    arff_input = r"c:\Users\Amulya\OneDrive\Desktop\IDS_PROJECT\KDDTest+.arff"
    csv_output = r"C:\Users\Amulya\IDS_Project\data\raw\KDDTest+.csv"
    
    # Ensure output directory exists
    Path(csv_output).parent.mkdir(parents=True, exist_ok=True)
    
    # Convert
    convert_arff_to_csv(arff_input, csv_output)
