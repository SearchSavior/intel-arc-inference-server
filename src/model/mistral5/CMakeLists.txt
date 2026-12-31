# Mistral 5's plug-in. The table of its weights over a checkpoint is host arithmetic in an archive of its own.
add_library(b70_mistral5_tensors STATIC tensors.cc)
target_link_libraries(b70_mistral5_tensors PUBLIC b70_mistral5_model b70_mqb_loader b70_mqb_experts)
target_compile_options(b70_mistral5_tensors PRIVATE -freflection)

# Mistral 5 Nano's chat format (chat.h): its prompt encoder and the parser of an answer. Host only.
add_library(b70_mistral5_chat STATIC chat.cc chat_mistral.cc chat_output.cc)
target_link_libraries(b70_mistral5_chat PUBLIC b70_mqb_chat)

# Its routed experts on the CPU, bit for bit the card's: no product and sum contracted into an fma.
add_library(b70_mistral5_cpu_expert STATIC cpu_expert.cc)
target_compile_options(b70_mistral5_cpu_expert PRIVATE -ffp-contract=off)
target_link_libraries(b70_mistral5_cpu_expert PUBLIC b70_mqb_experts_cpu)

# Its side of pictures: the image processor (picture.cc), the Pixtral vision tower (tower.cc) and the two as one
# (media.cc).
add_library(b70_mistral5_media STATIC picture.cc tower.cc media.cc)
target_compile_options(b70_mistral5_media PRIVATE -freflection)
target_link_libraries(b70_mistral5_media PUBLIC b70_mqb_media_image_tower)
b70_target_kernel_dir(b70_mistral5_media)

# Card r's share (share.h), its memory plan (plan.h), its decode lists (record.h), prompt units (prompt.h) and drafting layer
# (taps.h), and the answers of the card and the family (card.h, family.h).
add_library(b70_family_mistral5 STATIC share.cc plan.cc record.cc prompt.cc taps.cc card.cc family.cc)
target_compile_options(b70_family_mistral5 PRIVATE -freflection)
target_link_libraries(b70_family_mistral5 PUBLIC b70_mistral5_tensors b70_mistral5_cpu_expert b70_mistral5_media b70_row_lists b70_mqb_experts b70_mqb_expert_layer
                      b70_mqb_mnemosyne b70_mqb_prefill b70_mqb_speculation b70_row_moves b70_l0)
b70_target_kernel_dir(b70_family_mistral5)
