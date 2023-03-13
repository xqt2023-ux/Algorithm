file(GLOB proto_files "tron.proto")
GenProtobuf("${CMAKE_BINARY_DIR}/generated" proto_srcs proto_hdrs ${proto_files})
add_library(proto OBJECT ${proto_srcs} ${proto_hdrs})
target_include_directories(proto PUBLIC ${Protobuf_INCLUDE_DIRS})
target_link_libraries(proto PUBLIC ${Protobuf_LIBRARIES})
install(FILES ${proto_hdrs} DESTINATION ${Algorithm_INSTALL_INCLUDE_PREFIX}/algorithm)

set(Algorithm_LINKER_LIBS ${Algorithm_LINKER_LIBS} proto PARENT_SCOPE)
