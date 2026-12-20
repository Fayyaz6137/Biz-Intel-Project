import os
import shutil
from p_1_Configs.config_paths_and_params import REMOVE_OLD_DIRS, CREATE_DIRS
from p_1_Configs.p_0_config_logger import log_calls, print_log


@log_calls()
def clean_dirs():
    print_log('1.1 Removing Old Directories', 3)

    for file in REMOVE_OLD_DIRS:
        if os.path.exists(file):
            if os.path.isfile(file):
                os.remove(file)

                print_log(f"{file} -- Removed", 1)

            else:
                shutil.rmtree(file)

                print_log(f"{file} -- Removed", 1)

    print_log('1.1 Directories Removed', 2)


@log_calls()
def create_dirs():
    print_log('1.2 Creating New Directories', 3)

    for file in CREATE_DIRS:
        os.makedirs(file, exist_ok=True)

        print_log(f"{file} -- Created", 1)

    print_log('1.2 New Directories Created', 2)


@log_calls()
def config_dirs_main():
    print_log('1. SETTING UP DIRECTORIES', 4)

    # ----- 1.1 Removing Old DIRS ------- #
    # clean_dirs()

    # ----- 1.2 Creating New DIRS ------- #
    create_dirs()

    print_log(' 1. DIRECTORIES ALL SET UP', 5)
