# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

import random


def get_useragent(idx=None):
    if idx==None:
        idx=random.randint(0, len(_useragent_list)-1)
    print(f"User-Agent{idx}: {_useragent_list[idx]}")
    return _useragent_list[idx]


_useragent_list = [
]