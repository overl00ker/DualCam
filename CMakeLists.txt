cmake_minimum_required(VERSION 3.16)

project("DualCam" LANGUAGES CXX)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(CMAKE_AUTOMOC ON)
set(CMAKE_AUTOUIC ON)
set(CMAKE_AUTORCC ON)

option(DUALCAM_SEPARATE_VIEWER
       "Open the profile / 3-D surface viewers in the separate DualCamViewer process" OFF)

if(WIN32)
    if(MINGW)
        set(_dualcam_qt_kit "mingw_64")
        set(_dualcam_opencv "D:/opencv/build_mingw/install")
    else()
        set(_dualcam_qt_kit "msvc2022_64")
        set(_dualcam_opencv "D:/opencv/build")
    endif()
    if(NOT DEFINED CACHE{OpenCV_DIR})
        set(OpenCV_DIR "${_dualcam_opencv}" CACHE PATH "OpenCV build directory")
    endif()
    if(NOT DEFINED CACHE{Qt6_DIR})
        set(Qt6_DIR "D:/Qt/6.11.1/${_dualcam_qt_kit}/lib/cmake/Qt6" CACHE PATH "Qt6 cmake directory")
    endif()
endif()

find_package(OpenCV REQUIRED)
find_package(Qt6 REQUIRED COMPONENTS
    Core
    Gui
    Widgets
    Charts
    OpenGLWidgets
    OpenGL
    DataVisualization
)

set(DUALCAM_SOURCES
    main.cpp
    mainwindow.cpp
    mainwindow.h
    bayer_mono.cpp
    bayer_mono.h
    physics_metrics.cpp
    physics_metrics.h
    pipeline_diagram.cpp
    pipeline_diagram.h
    exif_writer.cpp
    exif_writer.h
    viewer_dialogs.cpp
    viewer_dialogs.h
    resource_monitor.cpp
    resource_monitor.h
    resources.qrc
)

add_executable(DualCam ${DUALCAM_SOURCES})
set_target_properties(DualCam PROPERTIES WIN32_EXECUTABLE TRUE)

if(WIN32)
    add_library(DualCamIcon OBJECT appicon.rc)
    set_target_properties(DualCamIcon PROPERTIES AUTOMOC OFF AUTOUIC OFF AUTORCC OFF)
    target_sources(DualCam PRIVATE $<TARGET_OBJECTS:DualCamIcon>)
endif()

target_include_directories(DualCam PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${OpenCV_INCLUDE_DIRS}
)

target_link_libraries(DualCam PRIVATE
    Qt6::Core
    Qt6::Gui
    Qt6::Widgets
    Qt6::Charts
    Qt6::OpenGLWidgets
    Qt6::OpenGL
    Qt6::DataVisualization
    ${OpenCV_LIBS}
)

if(DUALCAM_SEPARATE_VIEWER)
    target_compile_definitions(DualCam PRIVATE DUALCAM_SEPARATE_VIEWER)
endif()

if(NOT WIN32)
    find_package(PkgConfig QUIET)
    if(PkgConfig_FOUND)
        pkg_check_modules(DUALCAM_GST IMPORTED_TARGET gstreamer-1.0 gstreamer-app-1.0 gstreamer-video-1.0)
    endif()
endif()
if(DUALCAM_GST_FOUND)
    target_sources(DualCam PRIVATE gst_capture.cpp gst_capture.h)
    target_link_libraries(DualCam PRIVATE PkgConfig::DUALCAM_GST)
    target_compile_definitions(DualCam PRIVATE DUALCAM_HAVE_GST)
else()
    message(STATUS "GStreamer development files not found: libcamera capture goes through OpenCV (slower)")
endif()

add_executable(DualCamViewer
    viewer_main.cpp
    viewer_dialogs.cpp
    viewer_dialogs.h
)
set_target_properties(DualCamViewer PROPERTIES WIN32_EXECUTABLE TRUE)

target_include_directories(DualCamViewer PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
)

target_link_libraries(DualCamViewer PRIVATE
    Qt6::Core
    Qt6::Gui
    Qt6::Widgets
    Qt6::Charts
    Qt6::OpenGLWidgets
    Qt6::OpenGL
    Qt6::DataVisualization
)

enable_testing()
add_executable(test_exif test_exif.cpp exif_writer.cpp exif_writer.h)
target_include_directories(test_exif PRIVATE ${OpenCV_INCLUDE_DIRS})
target_link_libraries(test_exif PRIVATE ${OpenCV_LIBS})
add_test(NAME exif_roundtrip COMMAND test_exif)

add_executable(test_bayer_mono test_bayer_mono.cpp bayer_mono.cpp bayer_mono.h)
target_include_directories(test_bayer_mono PRIVATE ${CMAKE_CURRENT_SOURCE_DIR} ${OpenCV_INCLUDE_DIRS})
target_link_libraries(test_bayer_mono PRIVATE ${OpenCV_LIBS})
add_test(NAME bayer_mono COMMAND test_bayer_mono)

add_executable(test_physics_metrics test_physics_metrics.cpp physics_metrics.cpp physics_metrics.h)
target_include_directories(test_physics_metrics PRIVATE ${CMAKE_CURRENT_SOURCE_DIR} ${OpenCV_INCLUDE_DIRS})
target_link_libraries(test_physics_metrics PRIVATE ${OpenCV_LIBS})
add_test(NAME physics_metrics COMMAND test_physics_metrics)

if(WIN32)
    if(MINGW)
        set(_dualcam_runtime --compiler-runtime)
    else()
        set(_dualcam_runtime --no-compiler-runtime)
    endif()
    if(TARGET Qt6::windeployqt)
        add_custom_command(TARGET DualCam POST_BUILD
            COMMAND Qt6::windeployqt --no-translations ${_dualcam_runtime} "$<TARGET_FILE:DualCam>"
            VERBATIM)
    endif()
    if(CMAKE_VERSION VERSION_GREATER_EQUAL 3.21)
        foreach(_dualcam_target DualCam test_exif test_bayer_mono test_physics_metrics)
            add_custom_command(TARGET ${_dualcam_target} POST_BUILD
                COMMAND ${CMAKE_COMMAND} -E copy_if_different
                        $<TARGET_RUNTIME_DLLS:${_dualcam_target}> "$<TARGET_FILE_DIR:${_dualcam_target}>"
                COMMAND_EXPAND_LISTS)
        endforeach()
    else()
        message(WARNING "CMake >= 3.21 is needed to copy the OpenCV DLLs next to DualCam.exe")
    endif()
endif()
