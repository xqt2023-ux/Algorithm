function (GenProtobuf out_dir proto_src proto_hdr)
  set(${proto_src})
  set(${proto_hdr})

  foreach (fil ${ARGN})
    get_filename_component(abs_fil ${fil} ABSOLUTE)
    get_filename_component(fil_we ${fil} NAME_WE)
    get_filename_component(fil_dir ${fil} DIRECTORY)

    list(APPEND ${proto_src} "${out_dir}/${fil_we}.pb.cc")
    list(APPEND ${proto_hdr} "${out_dir}/${fil_we}.pb.h")

    add_custom_command(
      OUTPUT "${out_dir}/${fil_we}.pb.cc"
             "${out_dir}/${fil_we}.pb.h"
      COMMAND ${Protoc_EXECUTABLE} --proto_path=${fil_dir} --cpp_out=${out_dir} ${abs_fil}
      DEPENDS ${abs_fil}
      COMMENT "Running C++/Python protocol buffer compiler on ${fil}" VERBATIM)
  endforeach ()

  set_source_files_properties(${${proto_src}} ${${proto_hdr}} PROPERTIES GENERATED TRUE)
  set(${proto_src} ${${proto_src}} PARENT_SCOPE)
  set(${proto_hdr} ${${proto_hdr}} PARENT_SCOPE)
endfunction ()
