#include "protocol/common.hpp"

#include <charconv>
#include <iostream>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>
#include <string_view>

#if __has_include("quantization.hpp")
#include "quantization.hpp"
#define GATZK_SUPPLEMENTARY_HAS_QUANTIZATION 1
#else
#define GATZK_SUPPLEMENTARY_HAS_QUANTIZATION 0
#endif

namespace
{
    using gatzk::supplementary::RunOptions;
    using gatzk::supplementary::ScoreSourceOptions;
    using gatzk::supplementary::VerifyOptions;
    using gatzk::supplementary::VerifyBatchOptions;

    std::map<std::string, std::string> parse_flags(int argc, char **argv, int first,
                                                  const std::set<std::string> &allowed)
    {
        std::map<std::string, std::string> values;
        for (int i = first; i < argc;)
        {
            const std::string name = argv[i++];
            if (!name.starts_with("--") || !allowed.contains(name))
                throw std::runtime_error("unexpected option: " + name);
            if (i >= argc || std::string_view(argv[i]).starts_with("--"))
                throw std::runtime_error("missing value for option: " + name);
            if (!values.emplace(name, argv[i++]).second)
                throw std::runtime_error("option supplied more than once: " + name);
        }
        return values;
    }

    const std::string &required(const std::map<std::string, std::string> &values, const std::string &name)
    {
        const auto it = values.find(name);
        if (it == values.end() || it->second.empty())
            throw std::runtime_error("required option is missing: " + name);
        return it->second;
    }

    int parse_int(const std::string &value, const std::string &name)
    {
        int parsed = -1;
        const auto result = std::from_chars(value.data(), value.data() + value.size(), parsed, 10);
        if (result.ec != std::errc{} || result.ptr != value.data() + value.size() || parsed < 0)
            throw std::runtime_error(name + " must be a non-negative decimal integer");
        return parsed;
    }

    void print_usage(std::ostream &out)
    {
        out << "Usage:\n"
            << "  gatzk_supplementary prove --experiment lookup|neighborhood --scheme NAME --dataset ID \\\n"
            << "    --real-input PATH --real-input-metadata PATH --score-source PATH --srs PATH --witness-seed-file PATH \\\n"
            << "    --backend cpu|cuda [--device INDEX] --proof-out PATH --statement-out PATH --receipt-out PATH\n"
            << "  gatzk_supplementary verify --proof PATH --statement PATH --srs PATH --receipt-out PATH\n"
            << "  gatzk_supplementary verify-batch --manifest TSV\n"
            << "  gatzk_supplementary prepare-score-source --dataset ID --config PATH --real-input PATH \\\n"
            << "    --real-input-metadata PATH --output PATH --receipt-out PATH\n"
            << "  gatzk_supplementary quantization --dataset ID --config PATH --output-dir PATH\n";
    }

    int dispatch(int argc, char **argv)
    {
        if (argc < 2 || std::string_view(argv[1]) == "--help" || std::string_view(argv[1]) == "help")
        {
            print_usage(std::cout);
            return argc < 2 ? 2 : 0;
        }
        const std::string command = argv[1];
        if (command == "prove")
        {
            const auto values = parse_flags(argc, argv, 2,
                {"--experiment", "--scheme", "--dataset", "--real-input", "--real-input-metadata", "--score-source", "--srs",
                 "--witness-seed-file", "--backend", "--device", "--proof-out", "--statement-out", "--receipt-out"});
            RunOptions options;
            options.experiment = gatzk::supplementary::parse_experiment(required(values, "--experiment"));
            options.scheme = gatzk::supplementary::parse_scheme(required(values, "--scheme"));
            options.dataset_id = required(values, "--dataset");
            options.real_input_path = required(values, "--real-input");
            options.real_input_metadata_path = required(values, "--real-input-metadata");
            options.score_source_path = required(values, "--score-source");
            options.srs_path = required(values, "--srs");
            options.witness_seed_file = required(values, "--witness-seed-file");
            options.backend = required(values, "--backend");
            const auto device = values.find("--device");
            if (options.backend == "cuda")
            {
                if (device == values.end())
                    throw std::runtime_error("CUDA proving requires --device INDEX");
                options.device = parse_int(device->second, "--device");
            }
            else if (options.backend != "cpu" || device != values.end())
                throw std::runtime_error("--device is valid only with --backend cuda");
            options.proof_out = required(values, "--proof-out");
            options.statement_out = required(values, "--statement-out");
            options.receipt_out = required(values, "--receipt-out");
            gatzk::supplementary::run_prove(options);
            return 0;
        }
        if (command == "prepare-score-source")
        {
            const auto values = parse_flags(argc, argv, 2,
                {"--dataset", "--config", "--real-input", "--real-input-metadata", "--output", "--receipt-out"});
            ScoreSourceOptions options;
            options.dataset_id = required(values, "--dataset");
            options.config_path = required(values, "--config");
            options.real_input_path = required(values, "--real-input");
            options.real_input_metadata_path = required(values, "--real-input-metadata");
            options.output_path = required(values, "--output");
            options.receipt_out = required(values, "--receipt-out");
            gatzk::supplementary::run_prepare_score_source(options);
            std::cout << "SCORE_SOURCE_OK\n";
            return 0;
        }
        if (command == "verify")
        {
            const auto values = parse_flags(argc, argv, 2, {"--proof", "--statement", "--srs", "--receipt-out"});
            VerifyOptions options;
            options.proof_path = required(values, "--proof");
            options.statement_path = required(values, "--statement");
            options.srs_path = required(values, "--srs");
            options.receipt_out = required(values, "--receipt-out");
            gatzk::supplementary::run_verify(options);
            std::cout << "VERIFY_OK\n";
            return 0;
        }
        if (command == "verify-batch")
        {
            const auto values = parse_flags(argc, argv, 2, {"--manifest"});
            VerifyBatchOptions options;
            options.manifest_path = required(values, "--manifest");
            gatzk::supplementary::run_verify_batch(options);
            return 0;
        }
        if (command == "quantization")
        {
#if GATZK_SUPPLEMENTARY_HAS_QUANTIZATION
            const auto values = parse_flags(argc, argv, 2, {"--dataset", "--config", "--output-dir"});
            gatzk::supplementary::run_quantization_experiment(required(values, "--dataset"),
                                                               required(values, "--config"),
                                                               required(values, "--output-dir"));
            return 0;
#else
            throw std::runtime_error("quantization experiment source has not been added to this build");
#endif
        }
        throw std::runtime_error("unknown command: " + command);
    }
}

int main(int argc, char **argv)
{
    try
    {
        return dispatch(argc, argv);
    }
    catch (const std::exception &error)
    {
        std::cerr << "ERROR: " << error.what() << '\n';
        return 2;
    }
}
