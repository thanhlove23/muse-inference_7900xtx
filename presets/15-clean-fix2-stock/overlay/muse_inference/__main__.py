# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: Apache-2.0

from ._sealed_launch import adopt_gpu_lease

adopt_gpu_lease()

from .cli import main

raise SystemExit(main())
