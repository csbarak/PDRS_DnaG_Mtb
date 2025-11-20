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


def get_sequences() -> dict[str, str]:
    with open('data/Agilent_data/087730_1755763858190/SequenceList/087730_D_SequenceList_20250429.txt', 'r') as f:
        lines = [line.strip() for line in f]
    return dict(line.split('\t') for line in lines[1:])


def main(filename, *, dry_run=False):
    with open(filename, 'r') as f:
        lines = [line.strip() for line in f]
    
    organisms = filename.rsplit(os.sep, 1)[-1].split('_')[1:5]
    parts = filename.split('/')
    title = f'{parts[1][0]}/{parts[2][:3]}/...{parts[-1][-10:]}'
    
    heading = []
    global_properties = {}
    reading_data_flag = False
    sequences = get_sequences()

    with pymongo.MongoClient(MONGO_CONNECTION_STRING) as client:
        collection = client.get_database(MONGO_DB_NAME).get_collection(MONGO_COLLECTION_NAME)
        for line in tqdm.tqdm(lines, desc=title):
            if reading_data_flag:
                record: dict[str, typing.Any] = dict(zip(heading, [part.strip('"') for part in line.split('\t')]))
                if not record['Name']:
                    if record['ID'] not in sequences:
                        continue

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
                    
                    record_id = record['ID']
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


if __name__ == '__main__':
    files = [
        'data/1st PBM/600_60/20250820_Mt_Sa_Ft_Ba_5uMprotein_488_600_60_results_2-4- Sa.gpr',
        'data/1st PBM/600_60/20250820_Mt_Sa_Ft_Ba_5uMprotein_488_600_60_results_4-4 - Ba.gpr',
        'data/1st PBM/600_60/20250820_Mt_Sa_Ft_Ba_5uMprotein_488_600_60_results_1-4 - Mt.gpr',
        'data/1st PBM/600_60/20250820_Mt_Sa_Ft_Ba_5uMprotein_488_600_60_results_3-4- Ft.gpr',
        'data/1st PBM/700_70/20250820_Mt_Sa_Ft_Ba_5uMprotein_488_700_70_results_2-4 - Sa.gpr',
        'data/1st PBM/700_70/20250820_Mt_Sa_Ft_Ba_5uMprotein_488_700_70_results_4-4 - Ba.gpr',
        'data/1st PBM/700_70/20250820_Mt_Sa_Ft_Ba_5uMprotein_488_700_70_results_3-4 - Ft.gpr',
        'data/1st PBM/700_70/20250820_Mt_Sa_Ft_Ba_5uMprotein_488_700_70_results_1-4- Mt.gpr',
        'data/1st PBM/500_50/20250820_Mt_Sa_Ft_Ba_5uMprotein_488_500_50_results_3-4- Ft.gpr',
        'data/1st PBM/500_50/20250820_Mt_Sa_Ft_Ba_5uMprotein_488_500_50_results_1-4- Mt.gpr',
        'data/1st PBM/500_50/20250820_Mt_Sa_Ft_Ba_5uMprotein_488_500_50_results_2-4-Sa.gpr',
        'data/1st PBM/500_50/20250820_Mt_Sa_Ft_Ba_5uMprotein_488_500_50_results_4-4- Ba.gpr',
        'data/3rd PBM (+Control T7)/600_60/20250821_T7_Ms_Ec_Yp_5uMprotein_488_600_60_results_2-4.gpr',
        'data/3rd PBM (+Control T7)/600_60/20250821_T7_Ms_Ec_Yp_5uMprotein_488_600_60_results_1-4.gpr',
        'data/3rd PBM (+Control T7)/600_60/20250821_T7_Ms_Ec_Yp_5uMprotein_488_600_60_results_3-4.gpr',
        'data/3rd PBM (+Control T7)/600_60/20250821_T7_Ms_Ec_Yp_5uMprotein_488_600_60_results_4-4.gpr',
        'data/3rd PBM (+Control T7)/700_70/20250821_T7_Ms_Ec_Yp_5uMprotein_488_700_70_results_3-4.gpr',
        'data/3rd PBM (+Control T7)/700_70/20250821_T7_Ms_Ec_Yp_5uMprotein_488_700_70_results_1-4.gpr',
        'data/3rd PBM (+Control T7)/700_70/20250821_T7_Ms_Ec_Yp_5uMprotein_488_700_70_results_2-4.gpr',
        'data/3rd PBM (+Control T7)/700_70/20250821_T7_Ms_Ec_Yp_5uMprotein_488_700_70_results_4-4.gpr',
        'data/3rd PBM (+Control T7)/500_50/20250821_T7_Ms_Ec_Yp_5uMprotein_488_500_50_results_4-4.gpr',
        'data/3rd PBM (+Control T7)/500_50/20250821_T7_Ms_Ec_Yp_5uMprotein_488_500_50_results_1-4.gpr',
        'data/3rd PBM (+Control T7)/500_50/20250821_T7_Ms_Ec_Yp_5uMprotein_488_500_50_results_3-4.gpr',
        'data/3rd PBM (+Control T7)/500_50/20250821_T7_Ms_Ec_Yp_5uMprotein_488_500_50_results_2-4.gpr',
        'data/2nd PBM/600_60/20250821_Ms_Ec_Yp_Vc_5uMprotein_488_600_60_results_4-4.gpr',
        'data/2nd PBM/700_70/20250821_Ms_Ec_Yp_Vc_5uMprotein_488_700_70_results_4-4.gpr',
        'data/2nd PBM/500_50/20250821_Ms_Ec_Yp_Vc_5uMprotein_488_500_50_results_4-4.gpr'
    ]
    for filename in tqdm.tqdm(files):
        main(filename)
    print('done')
