# prepare_duolingo.py
import pandas as pd
import requests, os, zipfile
from tqdm import tqdm

def download_duolingo(data_dir='data'):
    """
    Downloads the Duolingo dataset from Harvard Dataverse (https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/N8XJME&version=1.0)

    Args:
        data_dir (str): The base directory for all data.
    """
    zip_path = os.path.join(data_dir, 'settles.acl16.learning_traces.13m.csv.gz')
    csv_path = os.path.join(data_dir, 'duolingo_raw.csv')
    
    os.makedirs(data_dir, exist_ok=True)

    if not os.path.exists(zip_path):
        print("Downloading Duolingo dataset...")
        url = "https://dataverse.harvard.edu/api/access/dataset/:persistentId/versions/1.0?persistentId=doi:10.7910/DVN/N8XJME"
        
        try:
            with requests.get(url, stream=True) as r:
                r.raise_for_status()
                total_size = int(r.headers.get('content-length', 0))
                with open(zip_path, 'wb') as f, tqdm(
                    desc="Downloading",
                    total=total_size,
                    unit='iB',
                    unit_scale=True,
                    unit_divisor=1024,
                ) as bar:
                    for chunk in r.iter_content(chunk_size=8192):
                        size = f.write(chunk)
                        bar.update(size)
            print("Download complete.")
        except requests.exceptions.RequestException as e:
            print(f"Error downloading file: {e}")
            if os.path.exists(zip_path):
                os.remove(zip_path)
            return None
        
    df = None
    try:
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            file_list = zip_ref.infolist()
            if not file_list:
                print("Error: ZIP file is empty.")
                return None
            
            with zip_ref.open(file_list[0]) as gzipped_file_in_memory:
                df = pd.read_csv(gzipped_file_in_memory, compression='gzip', low_memory=False)
                df.to_csv(csv_path, index=False)

    except Exception as e:
        print(f"An error occurred while reading the archive: {e}")
        return None

    return csv_path


def create_time_features(input_path, data_dir='data', output_filename='duolingo.csv'):
    """
    Engineers time-based features.
    
    Args:
        input_path (str): The path to the CSV file.
        output_filename (str): The path to save the final processed CSV file.
    """
    output_path = os.path.join(data_dir, output_filename)
    if os.path.exists(output_path):
        print(f"Final processed file {output_path} already exists. Skipping feature engineering.")
        return

    print("Creating time-based features...")
    df = pd.read_csv(input_path)

    df['timestamp'] = pd.to_datetime(df['timestamp'], unit='s')
    df.rename(columns={'user_id': 'actor_account_name'}, inplace=True)
    df = df[['actor_account_name', 'timestamp', 'lexeme_id', 'learning_language']]

    df['1d'] = df['timestamp'].dt.date
    df['1min'] = df['timestamp'].dt.strftime('%Y-%m-%d_%H:%M')
    df['15min'] = df['timestamp'].dt.floor('15min').dt.strftime('%Y-%m-%d_%H:%M')

    df.drop(columns=['timestamp'], inplace=True)
    
    for lan in df['learning_language'].unique():
        df_temp = df[df['learning_language'] == lan]
        save_path = os.path.join(data_dir, f'duolingo_{lan}.csv')
        df_temp.to_csv(save_path, index=False)

    df.to_csv(output_path, index=False)


def main():
    data_dir = 'data'
    csv_path = download_duolingo(data_dir)
    if csv_path:
        create_time_features(csv_path, data_dir)


if __name__ == '__main__':
    main()