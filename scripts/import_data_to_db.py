"""
Load raw GenePix (.gpr) arrays into MongoDB, one document per spot.

Originally written by Dor Genosar (2025-11-20). The pipeline never reads this
database: it reads files, so that a run can be repeated later. Use
`run_pipeline.py --stages db_export` to pull an array back out of it as a file.

    pip install pymongo tqdm              # not dependencies of the pipeline
    export MONGO_PASS=...                 # also MONGO_USER / MONGO_HOST / MONGO_PORT
    python scripts/import_data_to_db.py --with-controls data/MT_gpr_files/*.gpr

`--with-controls` also stores the control spots (bright and dark corners,
negative controls). Without it only the target probes are stored, and an array
exported from the database cannot be put through the QC control checks.
"""
import argparse
import glob
import pymongo
import re
import os
import tqdm
from datetime import datetime
import typing


HEADING_REGEX = re.compile(r'"[^"]+"(?:\t"[^"]+")+')
GLOBAL_PROP_REGEX = re.compile(r'"(?P<name>\w+)\=(?P<value>[^"]*)"')
ID_REGEX = re.compile(r'(?P<Target>[ATGC]{3})_(?P<Flanks>[ATCG]{2,3})_(?P<Variant>\d+)_Rep(?P<Replica>\d)')
MONGO_CONNECTION_STRING = f"mongodb://{os.getenv('MONGO_USER', 'root')}:{os.getenv('MONGO_PASS')}@{os.getenv('MONGO_HOST', 'localhost')}:{os.getenv('MONGO_PORT', '27017')}"
MONGO_DB_NAME = os.getenv('MONGO_DB', 'primases')
MONGO_COLLECTION_NAME = os.getenv('MONGO_COLLECTION', 'docks')


def parse_types(in_: str) -> typing.Any:
    if re.fullmatch(r'\d+', in_):
        return int(in_)
    elif re.fullmatch(r'\d*\.\d+', in_):
        return float(in_)
    elif re.fullmatch(r'\d{4}\/\d{2}\/\d{2}\s+\d{2}:\d{2}:\d{2}', in_):
        return datetime.strptime(in_, '%Y/%m/%d %H:%M:%S')
    elif ',' in in_:
        return [parse_types(part.strip()) for part in in_.split(',')]
    else:
        return in_


DEFAULT_SEQUENCE_LIST = ('data/me and Shankar Data from weitzman/258773010001/Agilent_data/'
                         '087730_1755763858190/SequenceList/087730_D_SequenceList_20250429.txt')


def get_sequences(path: str = DEFAULT_SEQUENCE_LIST) -> dict[str, str]:
    with open(path, 'r') as f:
        lines = [line.strip() for line in f]
    return dict(line.split('\t') for line in lines[1:])


def main(filename, *, dry_run=False, with_controls=False, sequence_list=DEFAULT_SEQUENCE_LIST):
    with open(filename, 'r') as f:
        lines = [line.strip() for line in f]
    
    organisms = filename.rsplit(os.sep, 1)[-1].split('_')[1:5]
    parts = filename.split('/')
    title = f'{parts[1][0]}/{parts[2][:3]}/...{parts[-1][-10:]}'
    
    heading = []
    global_properties = {}
    reading_data_flag = False
    sequences = get_sequences(sequence_list)

    with pymongo.MongoClient(MONGO_CONNECTION_STRING) as client:
        collection = client.get_database(MONGO_DB_NAME).get_collection(MONGO_COLLECTION_NAME)
        for line in tqdm.tqdm(lines, desc=title):
            if reading_data_flag:
                record: dict[str, typing.Any] = dict(zip(heading, [part.strip('"') for part in line.split('\t')]))
                # A target probe has an empty Name and an ID in the Agilent list.
                # Anything else is a control spot: stored only with --with-controls,
                # and kept with its Name so it can be told apart on the way out.
                is_target = not record['Name'] and record['ID'] in sequences
                if is_target or with_controls:
                    if is_target:
                        record.pop('Name')
                    record.update(global_properties)

                    # Parse types and remove empty values
                    empty_keys = []
                    for key, value in record.items():
                        if value == '':
                            empty_keys.append(key)
                        else:
                            record[key] = value if key.lower().endswith('id') else parse_types(value)
                    for key in empty_keys:
                        record.pop(key)

                    # Set after the type parsing above, which expects strings.
                    if not is_target:
                        record['IsControl'] = True
                    
                    record_id = record['ID']
                    if record_id in sequences:
                        record['Sequence'] = sequences[record_id]
                    if match:=ID_REGEX.fullmatch(record_id):
                        record['SequenceFeatures'] = {key: parse_types(value) for key, value in match.groupdict().items()}
                        record['SequenceID'] = record_id.rsplit('_', 1)[0]
                    
                    if not dry_run:
                        collection.insert_one(record)
            else:
                if match:=GLOBAL_PROP_REGEX.fullmatch(line):
                    prop = match.groupdict()
                    global_properties[prop['name']] = prop['value']
                elif global_properties:
                    if match:=HEADING_REGEX.fullmatch(line):
                        heading = [prop.strip('"') for prop in line.split('\t')]

                        # Parse organism from filename
                        array = global_properties.pop('ArrayOfArrays')
                        global_properties['Organism'] = organisms[int(array.split('-')[0]) - 1]

                        reading_data_flag = True
                    else:
                        raise ValueError('Unknown file format')


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('files', nargs='+', help='GenePix .gpr files, globs allowed')
    parser.add_argument('--with-controls', action='store_true',
                        help='also store control spots, which the QC checks need')
    parser.add_argument('--sequence-list', default=DEFAULT_SEQUENCE_LIST,
                        help='Agilent sequence list (default: %(default)s)')
    parser.add_argument('--dry-run', action='store_true', help='parse but write nothing')
    return parser.parse_args(argv)


if __name__ == '__main__':
    args = parse_args()
    files = [path for pattern in args.files for path in sorted(glob.glob(pattern)) or [pattern]]
    if not files:
        raise SystemExit('no files matched')
    for filename in tqdm.tqdm(files):
        main(filename, dry_run=args.dry_run, with_controls=args.with_controls,
             sequence_list=args.sequence_list)
    print('done')
