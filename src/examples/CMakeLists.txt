file(GLOB tmp "test_*.cpp")
set(algorithm_examples_src ${algorithm_examples_src} ${tmp})

set(algorithm_examples_src ${algorithm_examples_src} PARENT_SCOPE)
