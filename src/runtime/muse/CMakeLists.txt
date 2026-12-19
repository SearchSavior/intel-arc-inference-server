# Muse Glimmer 1.5's decode on one card (muse_engine.cc): the upload, the captured step and its replay - Level Zero.
add_library(b70_muse_runtime STATIC muse_engine.cc)
target_include_directories(b70_muse_runtime PUBLIC ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(b70_muse_runtime PUBLIC b70_l0 b70_muse_loader)
b70_target_kernel_dir(b70_muse_runtime)
