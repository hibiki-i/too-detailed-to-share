import os
import pandas as pd
from tqdm import tqdm
import zipfile
import gdown

def download_and_unzip_ednet(data_dir='data', ednet_dir='EdNet', kt4_dir='KT4'):
    """
    Downloads and unzips the EdNet-KT4 dataset from Google Drive (see https://github.com/riiid/ednet).

    Args:
        data_dir (str): The base directory for all data.
        ednet_dir (str): The subdirectory for the EdNet dataset.
        kt4_dir (str): The subdirectory for the KT4 portion of the dataset.
    """
    base_path = os.path.join(data_dir)
    ednet_path = os.path.join(base_path, ednet_dir)
    kt4_path = os.path.join(ednet_path, kt4_dir)
    zip_path = os.path.join(base_path, 'EdNet-KT4.zip')

    for path in [base_path, ednet_path, kt4_path]:
        os.makedirs(path, exist_ok=True)

    if not os.path.exists(zip_path):
        file_id = '1HHZwpeqMSowWhgEu0URBQQ3FizR9o9mT'
        gdown.download(id=file_id, output=zip_path, quiet=False)
    else:
        print(f"Zip file already found at {zip_path}. Skipping download.")

    if not os.listdir(kt4_path):
        print(f"Unzipping {zip_path} to {kt4_path}...")
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            for member in tqdm(zip_ref.infolist(), desc="Extracting"):
                if member.filename.startswith(f'{kt4_dir}/'):
                    zip_ref.extract(member, ednet_path)
        print("Unzipping complete.")
    else:
        print(f"Data directory {kt4_path} is not empty. Skipping unzip.")
    
    return kt4_path


def process_and_combine_csvs(folder_path, output_filename='data/ednet.csv'):
    """
    Reads all individual user CSVs, combines them, and saves the result.
    
    Args:
        folder_path (str): The path to the directory containing the user CSVs.
        output_filename (str): The path to save the combined CSV file.
    """
    if os.path.exists(output_filename):
        print(f"Combined file {output_filename} already exists. Skipping initial processing.")
        return

    print(f"Processing CSV files from {folder_path}...")
    dataframes = []
    
    csv_files = [f for f in os.listdir(folder_path) if f.endswith('.csv')]

    for filename in tqdm(csv_files, desc="Combining CSVs"):
        file_path = os.path.join(folder_path, filename)
        try:
            df = pd.read_csv(file_path)
            df['actor_account_name'] = os.path.splitext(filename)[0]
            dataframes.append(df)
        except pd.errors.EmptyDataError:
            print(f"Warning: {filename} is empty and will be skipped.")
        except Exception as e:
            print(f"Error processing {filename}: {e}")

    if not dataframes:
        print("No dataframes to combine. Exiting.")
        return

    print(f"Saving combined data to {output_filename}...")
    combined_df = pd.concat(dataframes, ignore_index=True)
    combined_df['timestamp'] = pd.to_datetime(combined_df['timestamp'], unit='ms')
    combined_df.to_csv(output_filename, index=False)


def create_time_features(input_filename='data/ednet.csv', output_filename='data/ednet_processed.csv'):
    """
    Reads the combined data and engineers time-based features.
    
    Args:
        input_filename (str): The path to the combined CSV file.
        output_filename (str): The path to save the final processed CSV file.
    """
    if os.path.exists(output_filename):
        print(f"Final processed file {output_filename} already exists. Skipping feature engineering.")
        return

    print("Creating time-based features...")
    df = pd.read_csv(input_filename, parse_dates=['timestamp'])

    df = df[['actor_account_name', 'timestamp', 'platform', 'item_id', 'action_type']]

    df['1d'] = df['timestamp'].dt.date
    df['1min'] = df['timestamp'].dt.strftime('%Y-%m-%d_%H:%M')
    df['15min'] = df['timestamp'].dt.floor('15min').dt.strftime('%Y-%m-%d_%H:%M')

    df = df.drop(columns=['timestamp'])

    df.to_csv(output_filename, index=False)
    print(f"Final processed data saved to {output_filename}")


def main():
    folder_path = download_and_unzip_ednet()

    combined_csv_path = 'data/ednet_combined.csv'
    process_and_combine_csvs(folder_path, combined_csv_path)

    processed_csv_path = 'data/ednet.csv'
    create_time_features(combined_csv_path, processed_csv_path)


if __name__ == '__main__':
    main()