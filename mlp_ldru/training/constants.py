"""Constants for the length generalization experiments."""
# Derived from https://github.com/google-deepmind/neural_networks_chomsky_hierarchy
# (Copyright 2024 DeepMind Technologies Limited, Apache License 2.0); modified.

import functools

import haiku as hk

from mlp_ldru.models import rnn
from mlp_ldru.models import transformer
import mlp_ldru.models.ldru_v2 as ldru_v2
from mlp_ldru.models import rt_ldru
from mlp_ldru.models import sdssm

s5_loaded = False
try: 
    from mlp_ldru.models import s5_ssm
    s5_loaded = True
    print("S5 architecture loaded successfully.")
except ImportError:
    print("WARNING: S5 architecture could not be imported. It can be installed from the S5 GitHub repository")
    print("There is one caveat with this: when installing the S5 package.\nYou must update any reference to `jax.numpy.DeviceArray` to `jax.array` in the S5 codebase.")
    print("This happens because the S5 codebase uses an older version of JAX.")
    print("If you do not plan to use S5, you can ignore this warning.")

from mlp_ldru.tasks.regular import cycle_navigation
from mlp_ldru.tasks.regular import even_pairs
from mlp_ldru.tasks.regular import modular_arithmetic
from mlp_ldru.tasks.regular import parity_check
from mlp_ldru.tasks.regular import n_prefix_symbols
from mlp_ldru.tasks.regular import tomita_1
from mlp_ldru.tasks.regular import tomita_3
from mlp_ldru.tasks.regular import tomita_4
from mlp_ldru.tasks.regular import tomita_5
from mlp_ldru.tasks.regular import tomita_6
from mlp_ldru.tasks.regular import tomita_7
from mlp_ldru.tasks.regular import d_n
from mlp_ldru.tasks.regular.ab_star_d_bc_star import AB_star_D_BC_star
from mlp_ldru.tasks.regular.abc_star_a_c_star import ABC_star_A_C_star
from mlp_ldru.tasks.regular.abab_star import ABAB_star
from mlp_ldru.tasks.regular.aa_bb_cc_dd_ee import AA_BB_CC_DD_EE

from mlp_ldru.training import curriculum as curriculum_lib

from mlp_ldru.models.ldru_v2 import BinaryOperator, GRCOperator, ElementwiseSum, LinearCat, GatedSum

MODEL_BUILDERS = {
    'rnn':
        functools.partial(rnn.make_rnn, rnn_core=hk.VanillaRNN),
    'lstm':
        functools.partial(rnn.make_rnn, rnn_core=hk.LSTM),
    # RegularGPT is a transformer_encoder with "0" layers.
    'transformer_encoder':
        transformer.make_transformer_encoder,
    'ldru':
        ldru_v2.make_ldru,
    'rt_ldru':
        rt_ldru.make_rt_ldru,
    'sdssm':
        functools.partial(
            sdssm.make_sdssm,
            Lp_norm=1.2),
}
if s5_loaded:
    MODEL_BUILDERS['s5'] = s5_ssm.make_s5_haiku

BINARY_OPERATORS = {
    'MLP': BinaryOperator,
    'GRC': GRCOperator,
    'elementwise_sum': ElementwiseSum,
    'linear': LinearCat,
    'gated_sum': GatedSum

}

CURRICULUM_BUILDERS = {
    'fixed': curriculum_lib.FixedCurriculum,
    'regular_increase': curriculum_lib.RegularIncreaseCurriculum,
    'reverse_exponential': curriculum_lib.ReverseExponentialCurriculum,
    'uniform': curriculum_lib.UniformCurriculum,
}

TASK_BUILDERS = {
    'modular_arithmetic':
        modular_arithmetic.ModularArithmetic,
    'parity_check':
        parity_check.ParityCheck,
    'even_pairs':
        even_pairs.EvenPairs,
    'cycle_navigation':
        cycle_navigation.CycleNavigation,
    'n_prefix_symbols':
        n_prefix_symbols.NPrefixSymbols,
    'tomita_1':
        tomita_1.Tomita1,
    'tomita_3':
        tomita_3.Tomita3,
    'tomita_4':
        tomita_4.Tomita4,
    'tomita_5':
        tomita_5.Tomita5,
    'tomita_6':
        tomita_6.Tomita6,
    'tomita_7':
        tomita_7.Tomita7,
    'd_n': d_n.D_n,
    'ab_star_d_bc_star': AB_star_D_BC_star,
    'abc_star_a_c_star': ABC_star_A_C_star,
    'abab_star': ABAB_star,
    'aa_bb_cc_dd_ee': AA_BB_CC_DD_EE,
}

TASK_LEVELS = {
    'modular_arithmetic': 'regular',
    'parity_check': 'regular',
    'even_pairs': 'regular',
    'cycle_navigation': 'regular',
    'n_prefix_symbols': 'regular',
    'tomita_1': 'regular',
    'tomita_3': 'regular',
    'tomita_4': 'regular',
    'tomita_5': 'regular',
    'tomita_6': 'regular',
    'tomita_7': 'regular',
    'd_n': 'regular',
    'ab_star_d_bc_star': 'regular',
    'abc_star_a_c_star': 'regular',
    'abab_star': 'regular',
    'aa_bb_cc_dd_ee': 'regular',
}
