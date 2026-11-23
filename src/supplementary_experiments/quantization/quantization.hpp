#pragma once

#include <string>

namespace gatzk::supplementary
{

    // Runs the full production fixed-point trace and a separate float32 GAT
    // forward pass over the same canonical graph, checkpoint, and FP inputs.
    // All files written by this entry point must remain below output_dir or
    // the supplementary experiment root.
    void run_quantization_experiment(const std::string &dataset_id, const std::string &config_path, const std::string &output_dir,
                                     bool reference_only = false, const std::string &output_tag = "");

} // namespace gatzk::supplementary
