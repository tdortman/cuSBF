project(
    'cuSBF',
    ['cuda', 'cpp', 'c'],
    version: '0.4.0',
    meson_version: '>= 1.3.0',
    default_options: [
        'warning_level=2',
        'cpp_std=c++20',
        'optimization=3',
    ],
)

cuda_arch_args = [
    '-gencode=arch=compute_120,code=sm_120',
    '-gencode=arch=compute_90,code=sm_90',
    '-gencode=arch=compute_80,code=sm_80',
]

cuda_args = [
    '-std=c++20',
    '--expt-extended-lambda',
    '--expt-relaxed-constexpr',
    '--generate-line-info',
] + cuda_arch_args

cccl_dep = subproject('cccl').get_variable('cccl_dep')
zlib_dep = subproject('zlib').get_variable('zlib_dep')
libdeflate_dep = subproject('libdeflate').get_variable('libdeflate_dep')

cusbf_dep = declare_dependency(
    include_directories: include_directories('include'),
    dependencies: [cccl_dep, zlib_dep, libdeflate_dep],
)

build_examples = (
    get_option('examples').enabled()
    or (get_option('examples').auto() and not meson.is_subproject())
)

build_benchmarks = (
    get_option('benchmarks').enabled()
    or (get_option('benchmarks').auto() and not meson.is_subproject())
)
build_tests = (
    get_option('tests').enabled()
    or (get_option('tests').auto() and not meson.is_subproject())
)

if build_benchmarks or build_examples
    cli11_dep = subproject('cli11').get_variable('cli11_dep')
endif

if build_examples
    subdir('examples')
endif

if build_benchmarks
    subdir('benchmarks')
endif

if build_tests
    subdir('tests')
endif