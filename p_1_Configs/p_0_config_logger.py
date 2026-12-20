from p_1_Configs.config_paths_and_params import LOG_PATH, LOGS_DIR
import os
import functools
import logging
import time
from typing import Literal, get_args
from colorama import Fore, Style, init


def setup_logging():
    os.makedirs(LOGS_DIR, exist_ok=True)
    logging.basicConfig(
        filename=LOG_PATH,
        format='%(asctime)s : %(levelname)s : %(message)s',
        datefmt='%H:%M:%S',
        level=logging.INFO
    )


logger = logging.getLogger(__name__)


def log_calls(new_line: bool = False):
    def decorator(fn):

        @functools.wraps(fn)
        def wrapper(*args, **kwargs):

            with open(LOG_PATH, "a", encoding="utf-8") as f:
                f.write(
                    "\n-----------------------------------------------------------------------------------------------------\n"
                )
            logger.info(
                f"START {fn.__name__.upper()}()"
                "\n-----------------------------------------------------------------------------------------------------"
            )

            start = time.perf_counter()

            try:
                result = fn(*args, **kwargs)
                with open(LOG_PATH, "a", encoding="utf-8") as f:
                    f.write(
                        "-----------------------------------------------------------------------------------------------------\n"
                    )
                logger.info(
                    f"END {fn.__name__.upper()}() IN {time.perf_counter() - start} SECONDS"
                    f"\n-----------------------------------------------------------------------------------------------------\n"
                )

                return result

            except Exception as exc:
                logger.exception(f"{fn.__name__} failed with {exc}")
                raise

        return wrapper

    return decorator


'''
 for print_log function
-------------------------------------------------------------
                  | during process = 1 | new process:   = 4 |
    msg_type - >  | file save      = 2 | end process:   = 5 |
                  | processing:    = 3 |                    |
-------------------------------------------------------------              
'''


def print_log(message, msg_type: Literal[1, 2, 3, 4, 5]):
    if type(msg_type) is not int or msg_type not in get_args(Literal[1, 2, 3, 4, 5]):
        raise ValueError("msg_type must be 1, 2, 3, 4 or 5")

    if msg_type not in (3, 4, 5):
        print(message) if msg_type == 1 else print(f"{Fore.GREEN}✓ {message} {Style.RESET_ALL}")
        logger.info(message)
    elif msg_type == 3:
        print(f"\n{Fore.CYAN}{message} ... {Style.RESET_ALL}")
    elif msg_type == 4:
        print(f'\n{"─" * 200}')
        print(f'{" " * 55} {Fore.LIGHTGREEN_EX}{message} ... {Style.RESET_ALL}')
        print(f'{"─" * 200}\n')
    elif msg_type == 5:
        print(f'\n {Fore.LIGHTGREEN_EX}✓ {message} DONE {Style.RESET_ALL} {"─" * 20}\n')
