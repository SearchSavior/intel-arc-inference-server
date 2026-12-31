# The binaries of media/: the picture and audio towers.
# Included by src/kernels/CMakeLists.txt, whose builders and shared settings it uses.

# The vision towers' kernels (docs/12-kernels.md, "Vision tower kernels" and "Inkling's vision tower"): one binary each,
# the GEMM epilogue in six forms of one source (the sixth, bias then SiLU, is d1-Omni-2B's audio downsampler's). The
# Qwen tower's are built for its fixed shapes (1152 wide, 16 heads of 72), so no shape is in their names; Inkling's
# (1024 wide, 16 heads of 64) are the same sources with defines and carry the width or the head size.
# tools/probe/vision_pocl.py and tools/probe/inkling_vision_pocl.py read the DEFINES of these lines to build each source
# on the CPU the way the card's binary is built: keep one add_ocloc_kernel to a line.
add_ocloc_kernel(media_layer_norm SOURCE ${B70_KERNEL_SRC_DIR}/media/layer_norm.cl)
add_ocloc_kernel(media_embed SOURCE ${B70_KERNEL_SRC_DIR}/media/embed.cl)
add_ocloc_kernel(media_qkv SOURCE ${B70_KERNEL_SRC_DIR}/media/qkv.cl)
add_ocloc_kernel(media_attn SOURCE ${B70_KERNEL_SRC_DIR}/media/attn.cl OPTIONS -cl-intel-256-GRF-per-thread)
add_ocloc_kernel(media_flash_attn SOURCE ${B70_KERNEL_SRC_DIR}/media/flash_attn.cl OPTIONS -cl-intel-256-GRF-per-thread)
add_ocloc_kernel(media_epilogue_bias SOURCE ${B70_KERNEL_SRC_DIR}/media/epilogue.cl DEFINES EPI=0)
add_ocloc_kernel(media_epilogue_resid SOURCE ${B70_KERNEL_SRC_DIR}/media/epilogue.cl DEFINES EPI=1)
add_ocloc_kernel(media_epilogue_gelu_tanh SOURCE ${B70_KERNEL_SRC_DIR}/media/epilogue.cl DEFINES EPI=2)
add_ocloc_kernel(media_epilogue_gelu_erf SOURCE ${B70_KERNEL_SRC_DIR}/media/epilogue.cl DEFINES EPI=3)
add_ocloc_kernel(media_layer_norm_1024 SOURCE ${B70_KERNEL_SRC_DIR}/media/layer_norm.cl DEFINES HIDDEN=1024 EPS=1e-5f)
add_ocloc_kernel(media_embed_halfpix SOURCE ${B70_KERNEL_SRC_DIR}/media/embed.cl DEFINES HIDDEN=1024 SIDE=32 HALF_PIXEL=1 CLS=1)
add_ocloc_kernel(media_qkv_pairs SOURCE ${B70_KERNEL_SRC_DIR}/media/qkv.cl DEFINES HIDDEN=1024 HD=64 PAIRWISE=1 CLS=1)
add_ocloc_kernel(media_attn_hd64 SOURCE ${B70_KERNEL_SRC_DIR}/media/attn_hd.cl DEFINES HD=64 OPTIONS -cl-intel-256-GRF-per-thread)
add_ocloc_kernel(media_flash_attn_hd64 SOURCE ${B70_KERNEL_SRC_DIR}/media/flash_attn.cl DEFINES HD=64 OPTIONS -cl-intel-256-GRF-per-thread)
add_ocloc_kernel(media_epilogue_resid_scaled SOURCE ${B70_KERNEL_SRC_DIR}/media/epilogue.cl DEFINES EPI=4)
add_ocloc_kernel(media_epilogue_bias_silu SOURCE ${B70_KERNEL_SRC_DIR}/media/epilogue.cl DEFINES EPI=5)
add_ocloc_kernel(media_layer_norm_1536 SOURCE ${B70_KERNEL_SRC_DIR}/media/layer_norm.cl DEFINES HIDDEN=1536 EPS=1e-5f)
add_ocloc_kernel(media_flash_attn_hd96 SOURCE ${B70_KERNEL_SRC_DIR}/media/flash_attn.cl DEFINES HD=96 RB=1 KT=64 OPTIONS -cl-intel-256-GRF-per-thread)
add_ocloc_kernel(media_tower_int4_int8 SOURCE ${B70_KERNEL_SRC_DIR}/media/tower_int4_int8.cl)
add_ocloc_kernel(media_flash_attn_hd128 SOURCE ${B70_KERNEL_SRC_DIR}/media/flash_attn.cl DEFINES HD=128 RB=1 KT=64 OPTIONS -cl-intel-256-GRF-per-thread)
add_ocloc_kernel(media_tower_pixtral SOURCE ${B70_KERNEL_SRC_DIR}/media/tower_pixtral.cl)
set_property(GLOBAL APPEND PROPERTY B70_VISION_KERNELS kernel_media_layer_norm kernel_media_embed kernel_media_qkv
                                                       kernel_media_attn kernel_media_flash_attn
                                                       kernel_media_epilogue_bias kernel_media_epilogue_resid
                                                       kernel_media_epilogue_gelu_tanh kernel_media_epilogue_gelu_erf
                                                       kernel_media_layer_norm_1024 kernel_media_embed_halfpix
                                                       kernel_media_qkv_pairs kernel_media_attn_hd64
                                                       kernel_media_flash_attn_hd64 kernel_media_epilogue_resid_scaled
                                                       kernel_media_epilogue_bias_silu kernel_media_layer_norm_1536
                                                       kernel_media_flash_attn_hd96 kernel_media_tower_int4_int8
                                                       kernel_media_flash_attn_hd128 kernel_media_tower_pixtral)
b70_variant(media SET lfm3 ROLE audio_conv 0 NAME media_audio_conv_in_C256 BUILD_IF B70_LFM3
            SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/media/audio_conv.cl DEFINES CH=256 IN_CH=1 SILU=1)
b70_variant(media SET lfm3 ROLE audio_conv 1 NAME media_audio_conv_dw_C256 BUILD_IF B70_LFM3
            SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/media/audio_conv.cl DEFINES CH=256 IN_CH=256)
b70_variant(media SET lfm3 ROLE audio_ln NAME media_layer_norm_D768 BUILD_IF B70_LFM3
            SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/media/layer_norm.cl DEFINES HIDDEN=768 EPS=1e-5f)
