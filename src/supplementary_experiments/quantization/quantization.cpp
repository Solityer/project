#include "quantization.hpp"

#include "gatzk/algebra/field.hpp"
#include "gatzk/model/gat.hpp"
#include "gatzk/protocol/prover.hpp"
#include "gatzk/protocol/trace.hpp"
#include "gatzk/util/config.hpp"

#include <openssl/evp.h>

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

namespace gatzk::supplementary
{
    namespace
    {

        using FloatMatrix32 = std::vector<std::vector<float>>;

        struct FloatHeadParameters
        {
            std::size_t input_dim = 0;
            std::size_t output_dim = 0;
            std::vector<float> seq_kernel;
            std::vector<float> attn_dst;
            std::vector<float> attn_src;
            std::vector<float> bias;
        };

        struct FloatHeadOutput
        {
            FloatMatrix32 output;
        };

        struct ErrorMetrics
        {
            double mae = 0.0;
            double rmse = 0.0;
            double max_absolute_error = 0.0;
            double relative_l2_error = 0.0;
            double reference_l2 = 0.0;
            double error_l2 = 0.0;
            std::size_t total_values = 0;
            std::size_t finite_reference_values = 0;
            std::size_t finite_fixed_values = 0;
            std::size_t finite_pairs = 0;
        };

        class ScopedCurrentPath
        {
        public:
            explicit ScopedCurrentPath(const std::filesystem::path &path) : previous_(std::filesystem::current_path())
            {
                std::filesystem::current_path(path);
            }
            ~ScopedCurrentPath()
            {
                std::error_code error;
                std::filesystem::current_path(previous_, error);
            }

        private:
            std::filesystem::path previous_;
        };

        class ScopedEnvironment
        {
        public:
            ScopedEnvironment(std::string name, std::string value) : name_(std::move(name))
            {
                if (const char *previous = std::getenv(name_.c_str()))
                {
                    had_previous_ = true;
                    previous_ = previous;
                }
                if (::setenv(name_.c_str(), value.c_str(), 1) != 0)
                {
                    throw std::runtime_error("failed to set process environment variable " + name_);
                }
            }
            ~ScopedEnvironment()
            {
                if (had_previous_)
                    (void)::setenv(name_.c_str(), previous_.c_str(), 1);
                else
                    (void)::unsetenv(name_.c_str());
            }

        private:
            std::string name_;
            std::string previous_;
            bool had_previous_ = false;
        };

        class Sha256
        {
        public:
            Sha256() : context_(EVP_MD_CTX_new())
            {
                if (context_ == nullptr || EVP_DigestInit_ex(context_, EVP_sha256(), nullptr) != 1)
                    throw std::runtime_error("failed to initialize SHA-256");
            }
            Sha256(const Sha256 &) = delete;
            Sha256 &operator=(const Sha256 &) = delete;
            ~Sha256()
            {
                EVP_MD_CTX_free(context_);
            }

            void update(const void *data, std::size_t size)
            {
                if (size != 0 && EVP_DigestUpdate(context_, data, size) != 1)
                    throw std::runtime_error("failed to update SHA-256");
            }

            std::string finish()
            {
                std::array<unsigned char, EVP_MAX_MD_SIZE> digest{};
                unsigned int size = 0;
                if (EVP_DigestFinal_ex(context_, digest.data(), &size) != 1)
                    throw std::runtime_error("failed to finalize SHA-256");
                std::ostringstream out;
                out << std::hex << std::setfill('0');
                for (unsigned int index = 0; index < size; ++index)
                    out << std::setw(2) << static_cast<unsigned int>(digest[index]);
                return out.str();
            }

        private:
            EVP_MD_CTX *context_ = nullptr;
        };

        std::string json_escape(const std::string &value)
        {
            std::string out;
            out.reserve(value.size() + 8);
            for (const auto ch : value)
            {
                switch (ch)
                {
                case '"':
                    out += "\\\"";
                    break;
                case '\\':
                    out += "\\\\";
                    break;
                case '\n':
                    out += "\\n";
                    break;
                case '\r':
                    out += "\\r";
                    break;
                case '\t':
                    out += "\\t";
                    break;
                default:
                    out += ch;
                    break;
                }
            }
            return out;
        }

        std::string sha256_file(const std::filesystem::path &path)
        {
            std::ifstream input(path, std::ios::binary);
            if (!input)
                throw std::runtime_error("cannot open file for provenance hash: " + path.string());
            Sha256 digest;
            std::array<char, 1U << 16U> buffer{};
            while (input)
            {
                input.read(buffer.data(), static_cast<std::streamsize>(buffer.size()));
                const auto count = input.gcount();
                if (count > 0)
                    digest.update(buffer.data(), static_cast<std::size_t>(count));
            }
            if (!input.eof())
                throw std::runtime_error("read error while hashing file: " + path.string());
            return digest.finish();
        }

        template <class T>
        void hash_little_endian(Sha256 &digest, T value)
        {
            static_assert(std::is_integral_v<T>);
            using U = std::make_unsigned_t<T>;
            U bits = static_cast<U>(value);
            std::array<std::uint8_t, sizeof(T)> bytes{};
            for (std::size_t index = 0; index < bytes.size(); ++index)
                bytes[index] = static_cast<std::uint8_t>((bits >> (index * 8U)) & static_cast<U>(0xffU));
            digest.update(bytes.data(), bytes.size());
        }

        std::uint32_t float_bits(float value)
        {
            std::uint32_t bits = 0;
            static_assert(sizeof(bits) == sizeof(value), "float32 hashing requires 32-bit float");
            std::memcpy(&bits, &value, sizeof(bits));
            return bits;
        }

        std::string hash_float_matrix(const FloatMatrix32 &matrix)
        {
            Sha256 digest;
            for (const auto &row : matrix)
            {
                for (const auto value : row)
                {
                    hash_little_endian(digest, float_bits(value));
                }
            }
            return digest.finish();
        }

        std::string hash_features(const data::LocalGraph &local)
        {
            Sha256 digest;
            for (const auto &row : local.features_fp)
            {
                for (const auto value : row)
                {
                    const auto narrowed = static_cast<float>(value);
                    hash_little_endian(digest, float_bits(narrowed));
                }
            }
            return digest.finish();
        }

        std::string hash_edges(const data::LocalGraph &local)
        {
            Sha256 digest;
            for (const auto &edge : local.edges)
            {
                hash_little_endian(digest, static_cast<std::uint64_t>(edge.src));
                hash_little_endian(digest, static_cast<std::uint64_t>(edge.dst));
                hash_little_endian(digest, static_cast<std::uint64_t>(edge.graph_id));
            }
            return digest.finish();
        }

        std::string hash_model_parameters(const model::ModelParameters &parameters)
        {
            Sha256 digest;
            auto hash_head = [&](const model::AttentionHeadParameters &head)
            {
                for (const auto &row : head.seq_kernel_fp)
                {
                    for (const auto value : row)
                        hash_little_endian(digest, float_bits(static_cast<float>(value)));
                }
                for (const auto value : head.attn_dst_kernel_fp)
                    hash_little_endian(digest, float_bits(static_cast<float>(value)));
                for (const auto value : head.attn_src_kernel_fp)
                    hash_little_endian(digest, float_bits(static_cast<float>(value)));
                for (const auto value : head.output_bias_fp)
                    hash_little_endian(digest, float_bits(static_cast<float>(value)));
            };
            for (const auto &layer : parameters.hidden_layers)
                for (const auto &head : layer.heads)
                    hash_head(head);
            for (const auto &head : parameters.output_layer.heads)
                hash_head(head);
            return digest.finish();
        }

        template <class T>
        std::string write_binary(const std::filesystem::path &path, const std::vector<T> &values)
        {
            static_assert(std::is_trivially_copyable_v<T>);
            const std::uint16_t endian_probe = 1U;
            if (*reinterpret_cast<const std::uint8_t *>(&endian_probe) != 1U)
                throw std::runtime_error("supplementary raw output writer expects a little-endian host");
            std::filesystem::create_directories(path.parent_path());
            const auto temporary = path.string() + ".partial";
            {
                std::ofstream output(temporary, std::ios::binary | std::ios::trunc);
                if (!output)
                    throw std::runtime_error("cannot create raw output: " + temporary);
                if (!values.empty())
                {
                    output.write(reinterpret_cast<const char *>(values.data()),
                                 static_cast<std::streamsize>(values.size() * sizeof(T)));
                }
                output.flush();
                if (!output)
                    throw std::runtime_error("failed writing raw output: " + temporary);
            }
            std::error_code error;
            std::filesystem::rename(temporary, path, error);
            if (error)
            {
                std::filesystem::remove(temporary);
                throw std::runtime_error("failed to publish raw output " + path.string() + ": " + error.message());
            }
            return sha256_file(path);
        }

        template <class Function>
        void parallel_for(std::size_t count, Function function)
        {
            if (count == 0)
                return;
            const auto available = std::max(1U, std::thread::hardware_concurrency());
            const auto thread_count = std::min<std::size_t>(available, std::max<std::size_t>(1, (count + 255U) / 256U));
            if (thread_count == 1)
            {
                for (std::size_t index = 0; index < count; ++index)
                    function(index);
                return;
            }
            std::vector<std::thread> workers;
            workers.reserve(thread_count);
            for (std::size_t worker = 0; worker < thread_count; ++worker)
            {
                const auto begin = count * worker / thread_count;
                const auto end = count * (worker + 1U) / thread_count;
                workers.emplace_back([&, begin, end]()
                                     {
                                         for (std::size_t index = begin; index < end; ++index)
                                             function(index);
                                     });
            }
            for (auto &worker : workers)
                worker.join();
        }

        FloatHeadParameters convert_head(const model::AttentionHeadParameters &parameters)
        {
            FloatHeadParameters out;
            out.input_dim = parameters.seq_kernel_fp.size();
            out.output_dim = model::attention_head_output_width(parameters);
            if (out.output_dim == 0 || out.input_dim == 0)
                throw std::runtime_error("checkpoint contains an empty attention projection");
            out.seq_kernel.resize(out.input_dim * out.output_dim);
            for (std::size_t row = 0; row < out.input_dim; ++row)
            {
                if (parameters.seq_kernel_fp[row].size() != out.output_dim)
                    throw std::runtime_error("checkpoint attention projection is not rectangular");
                for (std::size_t col = 0; col < out.output_dim; ++col)
                    out.seq_kernel[row * out.output_dim + col] = static_cast<float>(parameters.seq_kernel_fp[row][col]);
            }
            out.attn_dst.reserve(parameters.attn_dst_kernel_fp.size());
            for (const auto value : parameters.attn_dst_kernel_fp)
                out.attn_dst.push_back(static_cast<float>(value));
            out.attn_src.reserve(parameters.attn_src_kernel_fp.size());
            for (const auto value : parameters.attn_src_kernel_fp)
                out.attn_src.push_back(static_cast<float>(value));
            out.bias.reserve(parameters.output_bias_fp.size());
            for (const auto value : parameters.output_bias_fp)
                out.bias.push_back(static_cast<float>(value));
            if (out.attn_dst.size() != out.output_dim || out.attn_src.size() != out.output_dim)
                throw std::runtime_error("checkpoint attention vectors conflict with projection width");
            return out;
        }

        FloatHeadOutput run_attention_head(const FloatMatrix32 &input, const std::vector<data::Edge> &edges,
                                           const std::vector<std::size_t> &incoming_offsets,
                                           const std::vector<std::size_t> &incoming_sources,
                                           const FloatHeadParameters &parameters, bool apply_bias, bool apply_elu)
        {
            const auto node_count = input.size();
            if (node_count == 0)
                return {};
            if (input.front().size() != parameters.input_dim)
                throw std::runtime_error("float32 forward input width conflicts with checkpoint head");
            for (const auto &row : input)
            {
                if (row.size() != parameters.input_dim)
                    throw std::runtime_error("float32 forward matrix is ragged");
            }
            if (incoming_offsets.size() != node_count + 1U || incoming_sources.size() != edges.size())
                throw std::runtime_error("float32 forward graph layout shape mismatch");

            FloatMatrix32 projected(node_count, std::vector<float>(parameters.output_dim, 0.0F));
            parallel_for(node_count, [&](std::size_t node)
                         {
                             const auto &row = input[node];
                             auto &out = projected[node];
                             for (std::size_t inner = 0; inner < parameters.input_dim; ++inner)
                             {
                                 const auto value = row[inner];
                                 const auto *weights = parameters.seq_kernel.data() + inner * parameters.output_dim;
                                 for (std::size_t column = 0; column < parameters.output_dim; ++column)
                                     out[column] += value * weights[column];
                             }
                         });

            std::vector<float> e_dst(node_count, 0.0F);
            std::vector<float> e_src(node_count, 0.0F);
            parallel_for(node_count, [&](std::size_t node)
                         {
                             for (std::size_t column = 0; column < parameters.output_dim; ++column)
                             {
                                 e_dst[node] += projected[node][column] * parameters.attn_dst[column];
                                 e_src[node] += projected[node][column] * parameters.attn_src[column];
                             }
                         });

            FloatHeadOutput result;
            result.output.assign(node_count, std::vector<float>(parameters.output_dim, 0.0F));
            parallel_for(node_count, [&](std::size_t destination)
                         {
                             const auto begin = incoming_offsets[destination];
                             const auto end = incoming_offsets[destination + 1U];
                             if (begin == end)
                                 throw std::runtime_error("float32 forward found a node with no incoming self-loop/edge");
                             float maximum = -std::numeric_limits<float>::infinity();
                             for (std::size_t position = begin; position < end; ++position)
                             {
                                 const auto source = incoming_sources[position];
                                 const auto score = e_dst[destination] + e_src[source];
                                 const auto activated = score >= 0.0F ? score : 0.2F * score;
                                 maximum = std::max(maximum, activated);
                             }
                             float denominator = 0.0F;
                             for (std::size_t position = begin; position < end; ++position)
                             {
                                 const auto source = incoming_sources[position];
                                 const auto score = e_dst[destination] + e_src[source];
                                 const auto activated = score >= 0.0F ? score : 0.2F * score;
                                 const auto unnormalized = std::exp(activated - maximum);
                                 denominator += unnormalized;
                             }
                             const auto inverse = 1.0F / denominator;
                             auto &output = result.output[destination];
                             for (std::size_t position = begin; position < end; ++position)
                             {
                                 const auto source = incoming_sources[position];
                                 const auto score = e_dst[destination] + e_src[source];
                                 const auto activated = score >= 0.0F ? score : 0.2F * score;
                                 const auto alpha = std::exp(activated - maximum) * inverse;
                                 for (std::size_t column = 0; column < parameters.output_dim; ++column)
                                     output[column] += alpha * projected[source][column];
                             }
                             for (std::size_t column = 0; column < parameters.output_dim; ++column)
                             {
                                 auto value = output[column];
                                 if (apply_bias && column < parameters.bias.size())
                                     value += parameters.bias[column];
                                 if (apply_elu && value < 0.0F)
                                     value = std::expm1(value);
                                 output[column] = value;
                             }
                         });
            return result;
        }

        FloatMatrix32 run_float32_forward(const data::LocalGraph &local, const model::ModelParameters &parameters)
        {
            const auto node_count = local.features_fp.size();
            if (node_count != local.num_nodes || node_count == 0)
                throw std::runtime_error("canonical FP input row count conflicts with graph nodes");
            FloatMatrix32 input(node_count);
            for (const auto &row : local.features_fp)
            {
                if (row.size() != local.num_features)
                    throw std::runtime_error("canonical FP input matrix is ragged");
            }
            parallel_for(node_count, [&](std::size_t node)
                         {
                             input[node].reserve(local.features_fp[node].size());
                             for (const auto value : local.features_fp[node])
                                 input[node].push_back(static_cast<float>(value));
                         });
            if (input.front().empty() || input.front().size() != local.num_features)
                throw std::runtime_error("canonical FP input width conflicts with graph metadata");

            std::vector<std::size_t> incoming_offsets(node_count + 1U, 0);
            for (const auto &edge : local.edges)
            {
                if (edge.src >= node_count || edge.dst >= node_count)
                    throw std::runtime_error("canonical edge escapes the normalized local graph");
                ++incoming_offsets[edge.dst + 1U];
            }
            std::partial_sum(incoming_offsets.begin(), incoming_offsets.end(), incoming_offsets.begin());
            std::vector<std::size_t> cursor = incoming_offsets;
            std::vector<std::size_t> incoming_sources(local.edges.size(), 0);
            for (const auto &edge : local.edges)
                incoming_sources[cursor[edge.dst]++] = edge.src;

            for (const auto &layer : parameters.hidden_layers)
            {
                if (layer.heads.empty())
                    throw std::runtime_error("checkpoint hidden layer has no heads");
                std::vector<FloatMatrix32> head_outputs;
                head_outputs.reserve(layer.heads.size());
                std::size_t concat_width = 0;
                for (const auto &head : layer.heads)
                {
                    auto output = run_attention_head(input, local.edges, incoming_offsets, incoming_sources, convert_head(head), false, true);
                    concat_width += output.output.empty() ? 0 : output.output.front().size();
                    head_outputs.push_back(std::move(output.output));
                }
                FloatMatrix32 concatenated(node_count, std::vector<float>(concat_width, 0.0F));
                parallel_for(node_count, [&](std::size_t node)
                             {
                                 std::size_t offset = 0;
                                 for (const auto &head_output : head_outputs)
                                 {
                                     const auto &row = head_output[node];
                                     std::copy(row.begin(), row.end(), concatenated[node].begin() + static_cast<std::ptrdiff_t>(offset));
                                     offset += row.size();
                                 }
                             });
                input = std::move(concatenated);
            }

            const auto &output_parameters = parameters.output_layer;
            if (output_parameters.heads.empty())
                throw std::runtime_error("checkpoint output layer has no heads");
            const auto output_width = model::attention_head_output_width(output_parameters.heads.front());
            FloatMatrix32 logits(node_count, std::vector<float>(output_width, 0.0F));
            for (const auto &head_parameters : output_parameters.heads)
            {
                const auto output = run_attention_head(input, local.edges, incoming_offsets, incoming_sources,
                                                       convert_head(head_parameters), true, false);
                if (output.output.empty() || output.output.front().size() != output_width)
                    throw std::runtime_error("checkpoint output heads disagree on final logit width");
                parallel_for(node_count, [&](std::size_t node)
                             {
                                 for (std::size_t column = 0; column < output_width; ++column)
                                     logits[node][column] += output.output[node][column];
                             });
            }
            const auto average = 1.0F / static_cast<float>(output_parameters.heads.size());
            parallel_for(node_count, [&](std::size_t node)
                         {
                             for (auto &value : logits[node])
                                 value *= average;
                         });
            if (output_width != local.num_classes)
                throw std::runtime_error("float32 final logits width conflicts with canonical class count");
            return logits;
        }

        int compare_decimal(const std::string &left, const std::string &right)
        {
            if (left.size() != right.size())
                return left.size() < right.size() ? -1 : 1;
            if (left == right)
                return 0;
            return left < right ? -1 : 1;
        }

        std::string decimal_add_one(std::string value)
        {
            for (std::size_t index = value.size(); index-- > 0;)
            {
                if (value[index] != '9')
                {
                    ++value[index];
                    return value;
                }
                value[index] = '0';
            }
            value.insert(value.begin(), '1');
            return value;
        }

        std::string decimal_subtract(const std::string &left, const std::string &right)
        {
            if (compare_decimal(left, right) < 0)
                throw std::runtime_error("internal decimal subtraction underflow");
            std::string out(left);
            int borrow = 0;
            std::size_t right_index = right.size();
            for (std::size_t left_index = left.size(); left_index-- > 0;)
            {
                const int right_digit = right_index > 0 ? right[--right_index] - '0' : 0;
                int digit = (out[left_index] - '0') - right_digit - borrow;
                if (digit < 0)
                {
                    digit += 10;
                    borrow = 1;
                }
                else
                {
                    borrow = 0;
                }
                out[left_index] = static_cast<char>('0' + digit);
            }
            const auto first_nonzero = out.find_first_not_of('0');
            return first_nonzero == std::string::npos ? "0" : out.substr(first_nonzero);
        }

        std::string decimal_half(std::string value)
        {
            int carry = 0;
            for (auto &digit_char : value)
            {
                const int digit = carry * 10 + (digit_char - '0');
                digit_char = static_cast<char>('0' + digit / 2);
                carry = digit % 2;
            }
            const auto first_nonzero = value.find_first_not_of('0');
            return first_nonzero == std::string::npos ? "0" : value.substr(first_nonzero);
        }

        std::uint64_t parse_u64(const std::string &decimal, const std::string &label)
        {
            std::uint64_t value = 0;
            const auto result = std::from_chars(decimal.data(), decimal.data() + decimal.size(), value);
            if (result.ec != std::errc{} || result.ptr != decimal.data() + decimal.size())
                throw std::runtime_error(label + " does not fit in an unsigned 64-bit integer");
            return value;
        }

        std::int64_t signed_field_integer(const algebra::FieldElement &field, const std::string &modulus, const std::string &half_modulus)
        {
            const auto canonical = field.to_string();
            std::string magnitude = canonical;
            bool negative = false;
            if (compare_decimal(canonical, half_modulus) > 0)
            {
                magnitude = decimal_subtract(modulus, canonical);
                negative = true;
            }
            const auto unsigned_magnitude = parse_u64(magnitude, "signed public logit");
            constexpr auto maximum = static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max());
            if (unsigned_magnitude > maximum)
                throw std::runtime_error("signed public logit exceeds int64 range");
            const auto signed_magnitude = static_cast<std::int64_t>(unsigned_magnitude);
            return negative ? -signed_magnitude : signed_magnitude;
        }

        ErrorMetrics calculate_metrics(const FloatMatrix32 &reference, const std::vector<std::int64_t> &fixed_raw,
                                       std::uint64_t output_scale)
        {
            ErrorMetrics metrics;
            if (reference.empty() || reference.front().empty())
                throw std::runtime_error("cannot calculate metrics for an empty logit matrix");
            const auto output_width = reference.front().size();
            metrics.total_values = reference.size() * output_width;
            if (fixed_raw.size() != metrics.total_values)
                throw std::runtime_error("fixed public-logit count differs from reference output count");
            long double absolute_sum = 0.0L;
            long double error_square_sum = 0.0L;
            long double reference_square_sum = 0.0L;
            for (std::size_t node = 0; node < reference.size(); ++node)
            {
                if (reference[node].size() != output_width)
                    throw std::runtime_error("reference logit matrix is ragged");
                for (std::size_t column = 0; column < output_width; ++column)
                {
                    const auto reference_value = reference[node][column];
                    const auto fixed_value = static_cast<double>(fixed_raw[node * output_width + column]) /
                                             static_cast<double>(output_scale);
                    if (std::isfinite(reference_value))
                        ++metrics.finite_reference_values;
                    if (std::isfinite(fixed_value))
                        ++metrics.finite_fixed_values;
                    if (!std::isfinite(reference_value) || !std::isfinite(fixed_value))
                        continue;
                    ++metrics.finite_pairs;
                    const auto error = fixed_value - static_cast<double>(reference_value);
                    const auto absolute = std::abs(error);
                    absolute_sum += static_cast<long double>(absolute);
                    error_square_sum += static_cast<long double>(error) * static_cast<long double>(error);
                    reference_square_sum += static_cast<long double>(reference_value) * static_cast<long double>(reference_value);
                    metrics.max_absolute_error = std::max(metrics.max_absolute_error, absolute);
                }
            }
            if (metrics.finite_pairs != metrics.total_values)
                throw std::runtime_error("non-finite values found in complete logits (reference=" +
                                         std::to_string(metrics.finite_reference_values) + ", fixed=" +
                                         std::to_string(metrics.finite_fixed_values) + ", pairs=" +
                                         std::to_string(metrics.finite_pairs) + ", total=" + std::to_string(metrics.total_values) + ")");
            metrics.mae = static_cast<double>(absolute_sum / static_cast<long double>(metrics.total_values));
            metrics.rmse = std::sqrt(static_cast<double>(error_square_sum / static_cast<long double>(metrics.total_values)));
            metrics.error_l2 = std::sqrt(static_cast<double>(error_square_sum));
            metrics.reference_l2 = std::sqrt(static_cast<double>(reference_square_sum));
            if (metrics.reference_l2 == 0.0)
                metrics.relative_l2_error = metrics.error_l2 == 0.0 ? 0.0 : std::numeric_limits<double>::infinity();
            else
                metrics.relative_l2_error = metrics.error_l2 / metrics.reference_l2;
            return metrics;
        }

        void write_json_atomic(const std::filesystem::path &path, const std::string &contents)
        {
            std::filesystem::create_directories(path.parent_path());
            const auto temporary = path.string() + ".partial";
            {
                std::ofstream output(temporary, std::ios::trunc);
                if (!output)
                    throw std::runtime_error("cannot create result manifest: " + temporary);
                output << contents;
                output.flush();
                if (!output)
                    throw std::runtime_error("failed writing result manifest: " + temporary);
            }
            std::error_code error;
            std::filesystem::rename(temporary, path, error);
            if (error)
            {
                std::filesystem::remove(temporary);
                throw std::runtime_error("failed to publish result manifest " + path.string() + ": " + error.message());
            }
        }

        void require_within(const std::filesystem::path &root, const std::filesystem::path &path, const std::string &label)
        {
            const auto relative = path.lexically_relative(root);
            if (relative.empty() && path != root)
                throw std::runtime_error(label + " is not below supplementary root: " + path.string());
            if (relative == ".")
                return;
            if (relative.is_absolute() || (!relative.empty() && *relative.begin() == ".."))
                throw std::runtime_error(label + " escapes supplementary root: " + path.string());
        }

        std::filesystem::path resolve_config_path(const std::filesystem::path &project_root, const std::string &path)
        {
            const std::filesystem::path value(path);
            return (value.is_absolute() ? value : project_root / value).lexically_normal();
        }

        std::filesystem::path environment_path_or(const char *name, const std::filesystem::path &fallback)
        {
            const char *value = std::getenv(name);
            if (value == nullptr || *value == '\0')
                return fallback.lexically_normal();
            return std::filesystem::path(value).lexically_normal();
        }

        std::string format_double(double value)
        {
            if (std::isinf(value))
                return value < 0.0 ? "-inf" : "inf";
            std::ostringstream out;
            out << std::setprecision(17) << value;
            return out.str();
        }

        std::string format_json_double(double value)
        {
            if (std::isinf(value))
                return std::string("\"") + (value < 0.0 ? "-inf" : "inf") + "\"";
            if (std::isnan(value))
                return "null";
            return format_double(value);
        }

        std::string format_csv_field(const std::string &value)
        {
            if (value.find_first_of(",\"\r\n") == std::string::npos)
                return value;
            std::string out = "\"";
            for (const auto ch : value)
            {
                if (ch == '"')
                    out += "\"\"";
                else
                    out += ch;
            }
            out += '"';
            return out;
        }

    } // namespace

    void run_quantization_experiment(const std::string &dataset_id, const std::string &config_path, const std::string &output_dir,
                                     bool reference_only, const std::string &output_tag)
    {
        const std::filesystem::path config_file = std::filesystem::absolute(config_path).lexically_normal();
        if (!std::filesystem::is_regular_file(config_file))
            throw std::runtime_error("dataset config does not exist: " + config_file.string());
        const auto context_project_root = config_file.parent_path().parent_path();
        if (!std::filesystem::is_regular_file(context_project_root / "CMakeLists.txt") ||
            !std::filesystem::is_regular_file(context_project_root / "configs" / "quantization_scale_chain.cfg"))
            throw std::runtime_error("config path does not resolve to a canonical project root");
        const auto original_project_root = environment_path_or("GATZK_SUPPLEMENTARY_ORIGINAL_PROJECT_ROOT", context_project_root);
        const auto supplementary_root = environment_path_or(
            "GATZK_SUPPLEMENTARY_ROOT", original_project_root / "src" / "supplementary_experiments");
        if (!std::filesystem::is_directory(original_project_root) || !std::filesystem::is_directory(supplementary_root))
            throw std::runtime_error("original project or supplementary root does not exist");
        const auto output_root = std::filesystem::absolute(output_dir).lexically_normal();
        require_within(supplementary_root, output_root, "quantization output directory");
        std::filesystem::create_directories(output_root);
        const auto private_tmp = supplementary_root / "runtime" / "tmp";
        std::filesystem::create_directories(private_tmp);

        auto config = util::load_config(config_file.string());
        if (config.dataset != dataset_id)
            throw std::runtime_error("requested dataset id conflicts with config dataset");
        config.project_root = context_project_root.string();
        config.data_root = resolve_config_path(original_project_root, config.data_root).string();
        config.cache_root = resolve_config_path(original_project_root, config.cache_root).string();
        config.checkpoint_bundle = resolve_config_path(original_project_root, config.checkpoint_bundle).string();
        config.srs_path = resolve_config_path(original_project_root, config.srs_path).string();
        config.export_dir = output_root.string();
        config.auto_prepare_dataset = false;
        config.dump_trace = false;

        ScopedCurrentPath cwd(supplementary_root);
        ScopedEnvironment temporary_directory("TMPDIR", private_tmp.string());

        std::cout << "QUANTIZATION_CONTEXT_BEGIN dataset=" << dataset_id << std::endl;
        auto context = protocol::build_context(config, nullptr, false);
        std::cout << "QUANTIZATION_CONTEXT_READY dataset=" << dataset_id
                  << " nodes=" << context.local.num_nodes << " edges=" << context.local.edges.size()
                  << " graphs=" << context.local.graph_count << std::endl;

        const auto reference_logits = run_float32_forward(context.local, context.model);
        const auto reference_hash = hash_float_matrix(reference_logits);
        std::cout << "QUANTIZATION_FP32_READY dataset=" << dataset_id
                  << " rows=" << reference_logits.size()
                  << " width=" << (reference_logits.empty() ? 0 : reference_logits.front().size()) << std::endl;

        if (reference_only)
        {
            if (output_tag.empty() || !std::all_of(output_tag.begin(), output_tag.end(), [](unsigned char ch)
                                                   { return (ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') ||
                                                            (ch >= '0' && ch <= '9') || ch == '_' || ch == '-'; }))
                throw std::runtime_error("reference-only output tag must contain only ASCII letters, digits, '_' or '-'");
            const auto output_width = context.local.num_classes;
            const auto expected_values = context.local.num_nodes * output_width;
            if (reference_logits.size() != context.local.num_nodes ||
                (reference_logits.empty() ? 0 : reference_logits.front().size()) != output_width ||
                reference_logits.size() * output_width != expected_values)
                throw std::runtime_error("full-GAT FP32 final logits shape mismatch");
            std::vector<float> reference_flat;
            reference_flat.reserve(expected_values);
            for (const auto &row : reference_logits)
            {
                if (row.size() != output_width)
                    throw std::runtime_error("full-GAT FP32 logits have inconsistent row widths");
                for (const auto value : row)
                {
                    if (!std::isfinite(value))
                        throw std::runtime_error("full-GAT FP32 logits contain a non-finite value");
                    reference_flat.push_back(value);
                }
            }
            const auto model_hash = hash_model_parameters(context.model);
            const auto features_hash = hash_features(context.local);
            const auto edges_hash = hash_edges(context.local);
            const auto checkpoint_manifest_hash = sha256_file(std::filesystem::path(context.config.checkpoint_bundle) / "manifest.json");
            const auto checkpoint_tensor_hash = sha256_file(std::filesystem::path(context.config.checkpoint_bundle) / "tensors.npz");
            const auto reference_file = output_root / ("quantization_fp32_logits_" + dataset_id + "_" + output_tag + ".f32le");
            const auto manifest_file = output_root / ("quantization_fp32_manifest_" + dataset_id + "_" + output_tag + ".json");
            if (std::filesystem::exists(reference_file) || std::filesystem::exists(manifest_file))
                throw std::runtime_error("reference-only output already exists; refusing to overwrite an earlier run");
            const auto reference_file_hash = write_binary(reference_file, reference_flat);
            const auto context_id = environment_path_or("GATZK_SUPPLEMENTARY_CONTEXT_ID", "unknown");
            std::ostringstream manifest;
            manifest << "{\n"
                     << "  \"schema\": \"zkgat.supplementary.quantization_reference.v1\",\n"
                     << "  \"status\": \"SUCCESS\",\n"
                     << "  \"dataset\": \"" << json_escape(dataset_id) << "\",\n"
                     << "  \"mode\": \"fp32_full_forward_only\",\n"
                     << "  \"fixed_native_trace\": \"reused_from_prior_successful_run\",\n"
                     << "  \"input_preprocess_id\": \"" << json_escape(context.local.input_preprocess_id) << "\",\n"
                     << "  \"model_arch_id\": \"" << json_escape(context.model.model_arch_id) << "\",\n"
                     << "  \"model_param_id\": \"" << json_escape(context.model.model_param_id) << "\",\n"
                     << "  \"checkpoint_manifest_sha256\": \"" << checkpoint_manifest_hash << "\",\n"
                     << "  \"checkpoint_tensors_sha256\": \"" << checkpoint_tensor_hash << "\",\n"
                     << "  \"model_parameters_fp32_sha256\": \"" << model_hash << "\",\n"
                     << "  \"canonical_fp32_features_sha256\": \"" << features_hash << "\",\n"
                     << "  \"canonical_edges_sha256\": \"" << edges_hash << "\",\n"
                     << "  \"context_snapshot_id\": \"" << json_escape(context_id) << "\",\n"
                     << "  \"rows\": " << context.local.num_nodes << ",\n"
                     << "  \"output_dim\": " << output_width << ",\n"
                     << "  \"logit_count\": " << expected_values << ",\n"
                     << "  \"edge_count\": " << context.local.edges.size() << ",\n"
                     << "  \"graph_count\": " << context.local.graph_count << ",\n"
                     << "  \"output_scale\": " << context.config.quantization.s_out << ",\n"
                     << "  \"dtype\": \"float32_le\",\n"
                     << "  \"shape\": [" << context.local.num_nodes << ", " << output_width << "],\n"
                     << "  \"sha256\": \"" << reference_file_hash << "\",\n"
                     << "  \"path\": \"" << reference_file.filename().string() << "\",\n"
                     << "  \"forward\": \"same run_float32_forward implementation as full quantization experiment\"\n"
                     << "}\n";
            write_json_atomic(manifest_file, manifest.str());
            std::cout << "QUANTIZATION_FP32_ONLY_RESULT_OK dataset=" << dataset_id
                      << " rows=" << context.local.num_nodes << " graphs=" << context.local.graph_count
                      << " output_dim=" << output_width << " logits=" << expected_values
                      << " hash=" << reference_file_hash << "\n"
                      << "QUANTIZATION_FP32_ONLY_MANIFEST path=" << manifest_file << std::endl;
            return;
        }

        std::cout << "QUANTIZATION_FIXED_TRACE_BEGIN dataset=" << dataset_id << std::endl;
        const auto trace = protocol::build_trace(context, nullptr);
        std::cout << "QUANTIZATION_FIXED_TRACE_READY dataset=" << dataset_id
                  << " public_logits=" << trace.public_logits.size() << std::endl;

        const auto output_width = context.local.num_classes;
        const auto expected_values = context.local.num_nodes * output_width;
        if (reference_logits.size() != context.local.num_nodes ||
            (reference_logits.empty() ? 0 : reference_logits.front().size()) != output_width ||
            trace.public_logits.size() != expected_values)
            throw std::runtime_error("full-GAT final logits shape mismatch");
        const auto output_scale = context.config.quantization.s_out;
        if (output_scale != 16U)
            throw std::runtime_error("canonical final output scale is not the required S_out=16");

        const auto minus_one = algebra::FieldElement::from_signed(-1).to_string();
        const auto modulus = decimal_add_one(minus_one);
        const auto half_modulus = decimal_half(modulus);
        std::vector<std::int64_t> fixed_raw;
        fixed_raw.reserve(trace.public_logits.size());
        std::vector<double> fixed_dequantized;
        fixed_dequantized.reserve(trace.public_logits.size());
        for (const auto &logit : trace.public_logits)
        {
            const auto signed_value = signed_field_integer(logit, modulus, half_modulus);
            fixed_raw.push_back(signed_value);
            fixed_dequantized.push_back(static_cast<double>(signed_value) / static_cast<double>(output_scale));
        }

        const auto metrics = calculate_metrics(reference_logits, fixed_raw, output_scale);
        const auto model_hash = hash_model_parameters(context.model);
        const auto features_hash = hash_features(context.local);
        const auto edges_hash = hash_edges(context.local);
        const auto checkpoint_manifest_hash = sha256_file(std::filesystem::path(context.config.checkpoint_bundle) / "manifest.json");
        const auto checkpoint_tensor_hash = sha256_file(std::filesystem::path(context.config.checkpoint_bundle) / "tensors.npz");

        std::vector<float> reference_flat;
        reference_flat.reserve(expected_values);
        for (const auto &row : reference_logits)
            reference_flat.insert(reference_flat.end(), row.begin(), row.end());

        const auto reference_file = output_root / "fp32_logits.f32le";
        const auto fixed_raw_file = output_root / "fixed_logits_signed_i64le.bin";
        const auto fixed_file = output_root / "fixed_logits_dequantized_f64le.bin";
        const auto reference_file_hash = write_binary(reference_file, reference_flat);
        const auto fixed_raw_file_hash = write_binary(fixed_raw_file, fixed_raw);
        const auto fixed_file_hash = write_binary(fixed_file, fixed_dequantized);

        std::ostringstream manifest;
        manifest << "{\n"
                 << "  \"schema\": \"zkgat.supplementary.quantization.v1\",\n"
                 << "  \"status\": \"SUCCESS\",\n"
                 << "  \"dataset\": \"" << json_escape(dataset_id) << "\",\n"
                 << "  \"input_preprocess_id\": \"" << json_escape(context.local.input_preprocess_id) << "\",\n"
                 << "  \"model_arch_id\": \"" << json_escape(context.model.model_arch_id) << "\",\n"
                 << "  \"model_param_id\": \"" << json_escape(context.model.model_param_id) << "\",\n"
                 << "  \"checkpoint_manifest_sha256\": \"" << checkpoint_manifest_hash << "\",\n"
                 << "  \"checkpoint_tensors_sha256\": \"" << checkpoint_tensor_hash << "\",\n"
                 << "  \"model_parameters_fp32_sha256\": \"" << model_hash << "\",\n"
                 << "  \"canonical_fp32_features_sha256\": \"" << features_hash << "\",\n"
                 << "  \"canonical_edges_sha256\": \"" << edges_hash << "\",\n"
                 << "  \"rows\": " << context.local.num_nodes << ",\n"
                 << "  \"output_dim\": " << output_width << ",\n"
                 << "  \"logit_count\": " << expected_values << ",\n"
                 << "  \"edge_count\": " << context.local.edges.size() << ",\n"
                 << "  \"graph_count\": " << context.local.graph_count << ",\n"
                 << "  \"output_scale\": " << output_scale << ",\n"
                 << "  \"floating_point_reference\": \"float32 weights, inputs, projection, attention, softmax, aggregation, activation, output averaging\",\n"
                 << "  \"fixed_point_reference\": \"production build_trace public_logits; signed field decode; divide by S_out\",\n"
                 << "  \"finite_reference_values\": " << metrics.finite_reference_values << ",\n"
                 << "  \"finite_fixed_values\": " << metrics.finite_fixed_values << ",\n"
                 << "  \"finite_pairs\": " << metrics.finite_pairs << ",\n"
                 << "  \"mae\": " << format_json_double(metrics.mae) << ",\n"
                 << "  \"rmse\": " << format_json_double(metrics.rmse) << ",\n"
                 << "  \"max_absolute_error\": " << format_json_double(metrics.max_absolute_error) << ",\n"
                 << "  \"relative_l2_error\": " << format_json_double(metrics.relative_l2_error) << ",\n"
                 << "  \"reference_l2\": " << format_json_double(metrics.reference_l2) << ",\n"
                 << "  \"error_l2\": " << format_json_double(metrics.error_l2) << ",\n"
                 << "  \"zero_reference_norm_rule\": \"0 when error norm is also 0, otherwise infinity\",\n"
                 << "  \"graph_node_ptr\": [";
        for (std::size_t index = 0; index < context.local.node_ptr.size(); ++index)
        {
            if (index != 0)
                manifest << ", ";
            manifest << context.local.node_ptr[index];
        }
        manifest << "],\n  \"graph_edge_ptr\": [";
        for (std::size_t index = 0; index < context.local.edge_ptr.size(); ++index)
        {
            if (index != 0)
                manifest << ", ";
            manifest << context.local.edge_ptr[index];
        }
        manifest << "],\n"
                 << "  \"raw_outputs\": {\n"
                 << "    \"fp32_logits\": {\"path\": \"fp32_logits.f32le\", \"dtype\": \"float32\", \"shape\": [" << context.local.num_nodes << ", " << output_width << "], \"sha256\": \"" << reference_file_hash << "\"},\n"
                 << "    \"fixed_logits_signed\": {\"path\": \"fixed_logits_signed_i64le.bin\", \"dtype\": \"int64\", \"shape\": [" << context.local.num_nodes << ", " << output_width << "], \"sha256\": \"" << fixed_raw_file_hash << "\"},\n"
                 << "    \"fixed_logits_dequantized\": {\"path\": \"fixed_logits_dequantized_f64le.bin\", \"dtype\": \"float64\", \"shape\": [" << context.local.num_nodes << ", " << output_width << "], \"sha256\": \"" << fixed_file_hash << "\"}\n"
                 << "  }\n}\n";
        const auto csv_path = output_root / "quantization_error_row.csv";
        {
            const auto temporary = csv_path.string() + ".partial";
            std::ofstream csv(temporary, std::ios::trunc);
            if (!csv)
                throw std::runtime_error("cannot create quantization result row: " + temporary);
            csv << "dataset,status,node_count,edge_count,graph_count,output_dim,logit_count,output_scale,mae,rmse,max_absolute_error,relative_l2_error,reference_l2,error_l2,finite_reference_values,finite_fixed_values,finite_pairs,fp32_logits_sha256,fixed_logits_sha256,checkpoint_manifest_sha256,checkpoint_tensors_sha256,model_parameters_fp32_sha256,features_sha256,edges_sha256\n";
            csv << format_csv_field(dataset_id) << ",SUCCESS," << context.local.num_nodes << ',' << context.local.edges.size() << ','
                << context.local.graph_count << ',' << output_width << ',' << expected_values << ',' << output_scale << ','
                << format_double(metrics.mae) << ',' << format_double(metrics.rmse) << ','
                << format_double(metrics.max_absolute_error) << ',' << format_double(metrics.relative_l2_error) << ','
                << format_double(metrics.reference_l2) << ',' << format_double(metrics.error_l2) << ','
                << metrics.finite_reference_values << ',' << metrics.finite_fixed_values << ',' << metrics.finite_pairs << ','
                << reference_file_hash << ',' << fixed_file_hash << ',' << checkpoint_manifest_hash << ','
                << checkpoint_tensor_hash << ',' << model_hash << ',' << features_hash << ',' << edges_hash << '\n';
            csv.flush();
            if (!csv)
                throw std::runtime_error("failed writing quantization result row: " + csv_path.string());
            csv.close();
            std::error_code error;
            std::filesystem::rename(temporary, csv_path, error);
            if (error)
            {
                std::filesystem::remove(temporary);
                throw std::runtime_error("failed to publish quantization result row " + csv_path.string() + ": " + error.message());
            }
        }

        // Publish the success manifest last; runners use it as the atomic completion marker.
        write_json_atomic(output_root / "run_manifest.json", manifest.str());

        std::cout << "QUANTIZATION_RESULT_OK dataset=" << dataset_id
                  << " rows=" << context.local.num_nodes << " graphs=" << context.local.graph_count
                  << " output_dim=" << output_width << " mae=" << format_double(metrics.mae)
                  << " rmse=" << format_double(metrics.rmse)
                  << " max_abs=" << format_double(metrics.max_absolute_error)
                  << " relative_l2=" << format_double(metrics.relative_l2_error)
                  << " reference_hash=" << reference_hash << std::endl;
    }

} // namespace gatzk::supplementary
