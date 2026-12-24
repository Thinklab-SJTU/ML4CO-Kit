r"""
The utilities used to install the environment.
"""

# Copyright (c) 2024 Thinklab@SJTU
# ML4CO-Kit is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
# http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.


import os
import sys
import platform
import subprocess
import importlib.util
import gurobipy as gp
from packaging import version


class EnvChecker(object):
    def __init__(self):
        # System
        self.system = platform.system()

        # Basic (torch)
        self.torch_support = self._check_package("torch")

        # MindSpore (Ascend / learning_ms)
        self.mindspore_support = self._check_package("mindspore")

        # GNN4CO (scipy, wandb, pytorch_ligntning, torch-X)
        self.scipy_support = self._check_package("scipy")
        self.torch_scatter_support = self._check_package("torch_scatter")
        self.torch_sparse_support = self._check_package("torch_sparse")
        self.torch_spline_conv_support = self._check_package("torch_spline_conv")
        self.torch_cluster_support = self._check_package("torch_cluster")
        self.wandb_support = self._check_package("wandb")
        self.pytorch_lightning_support = self._check_package("pytorch_lightning")
        self.pyg_support = self._check_package("torch_geometric")

        # DreamPlace (torch_optimizer, ncg_optimizer)
        self.cairocffi_support = self._check_package("cairocffi")
        self.shapely_support = self._check_package("shapely")
        self.torch_optimizer_support = self._check_package("torch_optimizer")
        self.ncg_optimizer_support = self._check_package("ncg_optimizer")
        
        # Gurobi
        try:
            env = gp.Env(empty=True)
            env.start()
            self.gurobi_support = True
        except:
            self.gurobi_support = False
        
        # Cuda
        self.cuda_support = None

        # Python Version
        self.python_major = sys.version_info.major
        self.python_minor = sys.version_info.minor
        
    def _check_package(self, pkg: str) -> bool:
        return importlib.util.find_spec(pkg) is not None
    
    def check_gnn4co(self) -> bool:
        check_list = [
            self.torch_support,
            self.scipy_support,
            self.torch_scatter_support,
            self.torch_sparse_support,
            self.torch_spline_conv_support,
            self.torch_cluster_support,
            self.wandb_support,
            self.pytorch_lightning_support,
            self.pyg_support
        ]
        return all(check_list)

    def check_learning(self, backend: str = "pytorch") -> bool:
        if backend == "pytorch":
            return self.pytorch_lightning_support and self.wandb_support
        elif backend == "mindspore":
            return self.mindspore_support
        else:
            raise ValueError(f"Invalid backend: {backend}")

    def check_dreamplace(self) -> bool:
        check_list = [
            self.torch_support,
            self.scipy_support,
            self.cairocffi_support,
            self.shapely_support,
            self.torch_optimizer_support,
            self.ncg_optimizer_support
        ]
        return all(check_list)
    
    def check_torch(self) -> bool:
        return self.torch_support
    
    def check_gurobi(self) -> bool:
        return self.gurobi_support

    def check_cuda(self) -> bool:
        if self.cuda_support is None:
            if self.check_torch():
                import torch
                self.cuda_support = torch.cuda.is_available()
            else:
                self.cuda_support = False
        return self.cuda_support

    def check_cp39_or_later(self) -> bool:
        if self.python_major >= 3 and self.python_minor >= 10:
            return True
        else:
            # Since version 0.5.8, we will no longer support Python 3.9.
            raise ValueError(
                f"Python version {self.python_major}.{self.python_minor} is not supported. "
                "Please upgrade your Python version to at least 3.10."
            )

    def check_cp310_or_later(self) -> bool:
        if self.python_major >= 3 and self.python_minor >= 10:
            return True
        else:
            return False

    def check_cp311_or_later(self) -> bool:
        if self.python_major >= 3 and self.python_minor >= 11:
            return True
        else:
            return False
            
            
class EnvInstallHelper(object):
    def __init__(
        self, 
        pytorch_version: str = "2.1.0",
        use_cuda: bool = False,
        cuda_version: str = "121",
    ):
        self.pytorch_version = pytorch_version
        self.use_cuda = use_cuda
        self.cuda_version = cuda_version

    def _get_installed_version(self, pkg_name: str):
        try:
            output = subprocess.check_output(
                [
                    sys.executable,
                    "-c",
                    f"import {pkg_name}; print({pkg_name}.__version__)",
                ],
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
            return version.parse(output)
        except Exception:
            return None

    def get_pandas_requirement(self) -> str:
        # PyTorch < 2.4 is installed together with numpy<2.
        # pandas 3.1+ requires numpy>=2.0.2, while pandas 3.0.x still supports numpy 1.26.
        torch_version = version.parse(self.pytorch_version)
        numpy_version = self._get_installed_version("numpy")
        if (
            torch_version < version.parse("2.4.0")
            or numpy_version is None
            or numpy_version < version.parse("2.0.2")
        ):
            return "pandas>=2.0.0,<3.1"
        return "pandas>=2.0.0"
    
    def install(self):
        # numpy & torch
        if version.parse(self.pytorch_version) < version.parse("2.4.0"):
            os.system(f"pip install 'numpy<2'")
        os.system(f"pip install torch=={self.pytorch_version}")

        # pandas: match the installed torch / numpy versions
        os.system(f"pip install '{self.get_pandas_requirement()}'")
            
        # scipy
        os.system(f"pip install 'scipy>=1.10.1'")
        
        # torch-X (scatter, sparse, spline-conv, cluster)
        if self.use_cuda:
            torch_name = f"torch-{self.pytorch_version}+cu{self.cuda_version}"
        else:
            torch_name = f"torch-{self.pytorch_version}%2Bcpu"
        html_link = f"https://pytorch-geometric.com/whl/{torch_name}.html"
        os.system(f"pip install --no-index torch-scatter -f {html_link}")
        os.system(f"pip install --no-index torch-sparse -f {html_link}")
        os.system(f"pip install --no-index torch-spline-conv -f {html_link}")
        os.system(f"pip install --no-index torch-cluster -f {html_link}")
        
        # wandb
        os.system(f"pip install 'wandb>=0.20.0'")
        
        # pytorch-lightning
        os.system(f"pip install pytorch-lightning=={self.pytorch_version}")

        # pytorch-geometric
        os.system(f"pip install 'torch_geometric=={self.pytorch_version}'")

        # packages for dreamplace
        os.system(f"pip install 'cairocffi>=0.9.0'")
        os.system(f"pip install 'shapely>=1.7.0'")
        os.system(f"pip install 'torch_optimizer>=0.3.0'")
        os.system(f"pip install 'ncg_optimizer>=0.2.2'")