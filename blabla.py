import json

def tsv_header_to_json(filename):
    with open(filename, 'r') as file:
        header_line = file.readline().strip()
        headers = header_line.split('\t')
        result = {header: None for header in headers}
        print(json.dumps(result, indent=2))

if __name__ == '__main__':
    
    tsv_header_to_json("nq_unlabeled_output_500.tsv")
    