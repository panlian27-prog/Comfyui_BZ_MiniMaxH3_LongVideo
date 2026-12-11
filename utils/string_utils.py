import os
import folder_paths


def _SaveString(string, filename_prefix="text", file_extension=".txt"):
    output_dir = os.path.abspath(folder_paths.get_output_directory())
    full_output_folder, filename, counter, subfolder, filename_prefix = folder_paths.get_save_image_path(filename_prefix, output_dir)
    file = f"{filename}_{counter}_{file_extension}"
    full_file_path = os.path.abspath(os.path.join(full_output_folder, file))
    if os.path.commonpath((output_dir, full_file_path)) != output_dir:
        raise ValueError(f"Refuse to write file outside of output directory: {full_file_path}")
    while os.path.exists(full_file_path):
        counter += 1
        file = f"{filename}_{counter}_{file_extension}"
        full_file_path = os.path.abspath(os.path.join(full_output_folder, file))
    parent_dir = os.path.abspath(os.path.dirname(full_file_path))
    os.makedirs(parent_dir, exist_ok=True)
    
    with open(full_file_path, 'w', encoding="utf-8") as f:
        f.write(string)
    return full_file_path
