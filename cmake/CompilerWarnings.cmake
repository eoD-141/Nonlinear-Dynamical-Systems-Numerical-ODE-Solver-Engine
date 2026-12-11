# Per-compiler warning and optimisation flags for NDS targets.
function(nds_set_project_options target)
  if(MSVC)
    # /fp:precise keeps convergence-order tests reproducible (no /fp:fast).
    target_compile_options(${target} PRIVATE /W4 /permissive- /fp:precise /utf-8
      $<$<CONFIG:Release>:/O2>)
  else()
    target_compile_options(${target} PRIVATE -Wall -Wextra -Wpedantic -Wshadow -Wconversion
      $<$<CONFIG:Release>:-O3>)
    if(NDS_NATIVE)
      target_compile_options(${target} PRIVATE -march=native)
    endif()
  endif()
endfunction()
