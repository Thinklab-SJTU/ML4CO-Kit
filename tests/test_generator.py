r"""
Test Generator Module.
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
import numpy as np
root_folder = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, root_folder)


# Routing Problems
from tests.generator_test import (
    ATSPGenTester, 
    OPGenTester, 
    PCTSPGenTester, 
    SPCTSPGenTester, 
    TSPGenTester,
    CVRPGenTester, 
    CVRPBGenTester,
    CVRPBLGenTester,
    CVRPBLTWGenTester,
    CVRPBTWGenTester,
    CVRPLGenTester,
    CVRPLTWGenTester,
    CVRPTWGenTester,
    MTVRPGenTester,
)


# Graph Problems
from tests.generator_test import (
    MClGenTester, 
    MCutGenTester, 
    MISGenTester, 
    MVCGenTester
)


# Portfolio Problems
from ml4co_kit import MinVarPOGenerator, MaxRetPOGenerator
from tests.generator_test import (
    MinVarPOGenTester, 
    MaxRetPOGenTester, 
    MOPOGenTester
)


# QAP Problems
from tests.generator_test import (
    GMGenTester
)


# SAT Problems
from tests.generator_test import (
    SATPGenTester,
    SATAGenTester
)


# Test Generator
def test_generator():
    # Routing Problems
    ATSPGenTester().test()
    OPGenTester().test()
    PCTSPGenTester().test()
    SPCTSPGenTester().test()
    TSPGenTester().test()
    CVRPGenTester().test()
    CVRPBGenTester().test()
    CVRPBLGenTester().test()
    CVRPBLTWGenTester().test()
    CVRPBTWGenTester().test()
    CVRPLGenTester().test()
    CVRPLTWGenTester().test()
    CVRPTWGenTester().test()
    MTVRPGenTester().test()

    # Graph Problems
    MClGenTester().test()
    MCutGenTester().test()
    MISGenTester().test()
    MVCGenTester().test()
    
    # Portfolio Problems
    MinVarPOGenTester().test()
    MaxRetPOGenTester().test()
    MOPOGenTester().test()

    # QAP Problems
    GMGenTester().test()

    # SAT Problems
    SATPGenTester().test()
    SATAGenTester().test()
    

# Test that portfolio thresholds are computed for each instance
def test_portfolio_threshold_per_instance():
    np.random.seed(0)
    generator = MinVarPOGenerator()
    for _ in range(3):
        task = generator.generate()
        expected = np.mean(task.returns) * generator.required_returns_ratio
        assert np.isclose(task.required_returns, expected, rtol=1e-4)
    assert MinVarPOGenerator(required_returns=0.01).generate().required_returns == 0.01

    generator = MaxRetPOGenerator()
    for _ in range(3):
        task = generator.generate()
        expected = np.max(np.diag(task.cov)) * generator.max_var_ratio
        assert np.isclose(task.max_var, expected, rtol=1e-4)
    assert MaxRetPOGenerator(max_var=0.01).generate().max_var == 0.01


# Main
if __name__ == "__main__":
    test_generator()
    test_portfolio_threshold_per_instance()
