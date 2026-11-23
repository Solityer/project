#include "quantization.hpp"

#include <exception>
#include <iostream>
#include <stdexcept>
#include <string>

namespace
{

    std::string option_value(int argc, char **argv, int *index, const std::string &name)
    {
        if (*index + 1 >= argc)
            throw std::runtime_error("missing value for " + name);
        ++*index;
        return argv[*index];
    }

} // namespace

int main(int argc, char **argv)
{
    try
    {
        std::string dataset;
        std::string config;
        std::string output_dir;
        std::string output_tag;
        bool reference_only = false;
        for (int index = 1; index < argc; ++index)
        {
            const std::string argument = argv[index];
            if (argument == "--dataset")
                dataset = option_value(argc, argv, &index, argument);
            else if (argument == "--config")
                config = option_value(argc, argv, &index, argument);
            else if (argument == "--output-dir")
                output_dir = option_value(argc, argv, &index, argument);
            else if (argument == "--reference-only")
                reference_only = true;
            else if (argument == "--output-tag")
                output_tag = option_value(argc, argv, &index, argument);
            else if (argument == "--help" || argument == "-h")
            {
                std::cout << "Usage: gatzk_quantization --dataset NAME --config CONFIG --output-dir DIR\n"
                             "       gatzk_quantization --dataset NAME --config CONFIG --output-dir DIR --reference-only --output-tag TAG\n";
                return 0;
            }
            else
                throw std::runtime_error("unknown option: " + argument);
        }
        if (dataset.empty() || config.empty() || output_dir.empty())
            throw std::runtime_error("--dataset, --config, and --output-dir are required");
        if (reference_only && output_tag.empty())
            throw std::runtime_error("--reference-only requires a unique --output-tag");
        if (!reference_only && !output_tag.empty())
            throw std::runtime_error("--output-tag is valid only with --reference-only");
        gatzk::supplementary::run_quantization_experiment(dataset, config, output_dir, reference_only, output_tag);
        return 0;
    }
    catch (const std::exception &error)
    {
        std::cerr << "QUANTIZATION_ERROR " << error.what() << '\n';
        return 1;
    }
}
