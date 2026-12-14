#include <algorithm>
#include <iostream>

#include "crypto/transcript.hpp"
#include "data/loader.hpp"
#include "model/gat.hpp"
#include "protocol/crpc.hpp"

namespace
{
    using namespace gatzk;
    using algebra::FieldElement;

    void require(bool condition, const char *message)
    {
        if (!condition) throw std::runtime_error(message);
    }

    crypto::KZGKeyPair acceptance_key(std::size_t count, const std::shared_ptr<algebra::RootOfUnityDomain> &domain,
                                      const std::shared_ptr<algebra::RootOfUnityDomain> &node_domain)
    {
        auto tau = FieldElement::zero();
        while (tau.is_zero() || domain->zero_polynomial_eval(tau).is_zero())
        {
            mcl::Fr sample;
            sample.setByCSPRNG();
            tau = FieldElement::from_native(sample);
        }
        crypto::G1Point g1;
        crypto::G2Point g2;
        mcl::bn::hashAndMapToG1(g1.value, "Cora CRPC acceptance G1");
        mcl::bn::hashAndMapToG2(g2.value, "Cora CRPC acceptance G2");

        std::vector<FieldElement> powers(count, FieldElement::one());
        for (std::size_t i = 1; i < count; ++i) powers[i] = powers[i - 1] * tau;
        auto lagrange = domain->barycentric_weights(tau);
        crypto::KZGKeyPair key;
        key.pk.degree_bound = key.vk.degree_bound = count - 1;
        key.g1_generator = key.pk.g1_generator = key.vk.g1_generator = g1;
        key.g2_one = key.vk.g2_one = g2;
        key.g2_tau = key.vk.g2_tau = crypto::g2_mul(g2, tau);
        key.g2_one_prepared = key.vk.g2_one_prepared = std::make_shared<crypto::PreparedG2>(crypto::prepare_g2(key.vk.g2_one));
        key.g2_tau_prepared = key.vk.g2_tau_prepared = std::make_shared<crypto::PreparedG2>(crypto::prepare_g2(key.vk.g2_tau));
        key.pk.powers_g1 = std::make_shared<std::vector<crypto::G1Point>>(crypto::g1_mul_same_base_batch(g1, powers));
        key.pk.lagrange_srs_by_domain.emplace(domain->name, std::make_shared<std::vector<crypto::G1Point>>(crypto::g1_mul_same_base_batch(g1, lagrange)));
        key.pk.lagrange_srs_by_domain.emplace(node_domain->name,
                                             std::make_shared<std::vector<crypto::G1Point>>(crypto::g1_mul_same_base_batch(g1, node_domain->barycentric_weights(tau))));
        return key;
    }

    std::vector<crypto::Commitment> commit_columns(const char *label, std::span<const FieldElement> matrix, std::size_t rows, std::size_t columns,
                                                    const std::shared_ptr<algebra::RootOfUnityDomain> &domain, const crypto::KZGKeyPair &key)
    {
        std::vector<std::pair<std::string, algebra::Polynomial>> source_polynomials;
        for (std::size_t j = 0; j < columns; ++j)
        {
            const auto name = std::string(label) + "/" + std::to_string(j);
            std::vector<FieldElement> values;
            values.reserve(rows);
            for (std::size_t i = 0; i < rows; ++i) values.push_back(matrix[i * columns + j]);
            auto polynomial = algebra::Polynomial::from_evaluations(name, std::move(values), domain);
            std::vector<FieldElement> masks(2);
            for (auto &mask : masks)
            {
                mcl::Fr sample;
                sample.setByCSPRNG();
                mask = FieldElement::from_native(sample);
            }
            polynomial.set_zero_domain_blinder(std::move(masks));
            source_polynomials.emplace_back(name, std::move(polynomial));
        }
        return crypto::KZG::commit_owned_batch(std::move(source_polynomials), key);
    }

    void check_relation(const protocol::CrpcLayout &layout, std::span<const FieldElement> left, std::span<const FieldElement> right,
                        std::span<const FieldElement> output, const crypto::KZGKeyPair &key,
                        const std::shared_ptr<algebra::RootOfUnityDomain> &domain, const std::shared_ptr<algebra::RootOfUnityDomain> &node_domain, bool valid)
    {
        using namespace protocol;
        const auto witness = commit_crpc(layout, "cora-projection", left, right, output, key);
        const auto tail_blocks = commit_crpc_tail_views(witness, domain, 2, "cora-coefficient-tails", key);
        const auto left_columns = layout.public_left ? std::vector<crypto::Commitment>{} : commit_columns("left", left, layout.rows, layout.inner, node_domain, key);
        const auto right_columns = commit_columns("right", right, layout.inner, layout.columns, domain, key);
        const auto output_columns = commit_columns("output", output, layout.rows, layout.columns, node_domain, key);
        crypto::Transcript transcript("Cora CRPC module acceptance");
        transcript.absorb_text("shape", std::to_string(layout.rows) + "/" + std::to_string(layout.inner) + "/" + std::to_string(layout.columns));
        for (const auto &commitment : witness.commitments)
            transcript.absorb_commitment(commitment.name, commitment.point);
        for (const auto &commitment : tail_blocks)
            transcript.absorb_commitment(commitment.name, commitment.point);
        for (const auto *columns : {&left_columns, &right_columns, &output_columns})
            for (const auto &commitment : *columns) transcript.absorb_commitment(commitment.name, commitment.point);
        const auto nonzero = [](const FieldElement &point) { return point.is_zero(); };
        const auto basis_gamma = transcript.challenge_excluding("basis/gamma", nonzero);
        const auto chi = transcript.challenge_excluding("basis/chi", nonzero);
        const auto basis = crpc_basis_polynomial(witness, chi, "cora-basis");
        const auto basis_value = basis.opening_polynomial->evaluate(basis_gamma);
        const auto states = commit_crpc_basis_states(layout, {left_columns, right_columns, output_columns, tail_blocks}, basis_gamma, chi,
                                                     4, "coefficient-sum-state", key);
        for (const auto &state : states) transcript.absorb_commitment(state.name, state.point);
        transcript.absorb_scalar("basis/value", basis_value);
        const auto gamma = transcript.challenge_excluding("crpc/gamma", nonzero);
        const auto values = evaluate_crpc(witness, gamma);
        for (const auto &value : values) transcript.absorb_scalar("crpc/value", value);
        const auto rho = transcript.challenge_excluding("crpc/rho", nonzero);
        const auto folded = fold_crpc_opening(witness, rho, "cora-crpc-fold");
        const auto folded_value = algebra::horner(values, rho);
        const auto opening = crypto::KZG::open_point_group({folded}, gamma, {folded_value}, FieldElement::one(), key);
        require(crypto::KZG::verify_point_group(witness.commitments, gamma, values, rho, opening, key.vk), "authentic C13 KZG opening failed");
        require(verify_crpc_opening(layout, witness.commitments, gamma, values, rho, opening, key.vk,
                                    layout.public_left ? left : std::span<const FieldElement>{}) == valid,
                "C12 did not distinguish authentic and changed projection");
        if (!valid) return;

        const auto basis_opening = crypto::KZG::open_point_group({basis}, basis_gamma, {basis_value}, FieldElement::one(), key);
        const auto verifier_basis = crpc_basis_commitment(layout, witness.commitments, chi, "cora-basis");
        require(crypto::KZG::verify_point_group({verifier_basis}, basis_gamma, {basis_value}, FieldElement::one(), basis_opening, key.vk),
                "authentic B8b KZG opening failed");
        const auto one = FieldElement::one();
        const auto zero = FieldElement::zero();
        const auto endpoint = crpc_basis_endpoint(states, basis_value, key.pk.g1_generator, "basis-endpoint", true);
        const auto verifier_endpoint = crpc_basis_endpoint(states, basis_value, key.vk.g1_generator, "basis-endpoint", false);
        const auto endpoint_opening = crypto::KZG::open_point_group({endpoint}, one, {zero}, one, key);
        require(states.size() == 2 && crypto::KZG::verify_point_group({verifier_endpoint}, one, {zero}, one, endpoint_opening, key.vk),
                "B8c joint native-domain state endpoint did not bind the coefficient opening");
        const std::vector<std::string> left_domains(left_columns.size(), node_domain->name);
        const std::vector<std::string> right_domains(right_columns.size(), domain->name);
        const std::vector<std::string> output_domains(output_columns.size(), node_domain->name);
        const CrpcBasisSourceDomains source_domains{left_domains, right_domains, output_domains, domain->name, domain->size};
        for (const auto &state : states)
        {
            const auto &polynomial = *state.opening_polynomial;
            const auto &native = *polynomial.domain;
            const auto z = transcript.challenge_excluding("basis/domain/" + native.name, [&](const FieldElement &point)
            { return native.zero_polynomial_eval(point).is_zero(); });
            const auto lagrange = native.barycentric_weights(z);
            const auto evaluate_columns = [&](std::span<const crypto::Commitment> columns)
            {
                std::vector<FieldElement> opened;
                opened.reserve(columns.size());
                for (const auto &column : columns)
                    opened.push_back(column.opening_polynomial->domain->name == native.name ? column.opening_polynomial->evaluate(z) : zero);
                return opened;
            };
            const auto left_opened = evaluate_columns(left_columns);
            const auto right_opened = evaluate_columns(right_columns);
            const auto output_opened = evaluate_columns(output_columns);
            const auto tail_opened = evaluate_columns(tail_blocks);
            const auto opened = [&](CrpcSource kind, std::size_t column)
            {
                switch (kind)
                {
                case CrpcSource::Left: return left_opened.at(column);
                case CrpcSource::Right: return right_opened.at(column);
                case CrpcSource::Output: return output_opened.at(column);
                case CrpcSource::Tail: return tail_opened.at(column);
                }
                throw std::runtime_error("unexpected CRPC basis source kind");
            };
            auto expected = zero;
            std::size_t cursor = 0;
            crpc_basis_contributions(layout, basis_gamma, chi, [&](CrpcSource kind, std::size_t row, std::size_t col, const FieldElement &weight)
            {
                if (kind == CrpcSource::Tail)
                {
                    if (native.name == domain->name)
                        expected += lagrange[cursor % (domain->size - 1)] * weight * opened(kind, cursor / (domain->size - 1));
                    ++cursor;
                }
                else if ((kind == CrpcSource::Right ? domain->name : node_domain->name) == native.name)
                    expected += lagrange[row] * weight * opened(kind, col);
            });
            const auto current = polynomial.evaluate(z);
            const auto next = polynomial.evaluate(z * native.omega);
            const auto actual = evaluate_crpc_basis_residual(layout, source_domains, native, basis_gamma, chi, z, current, next, opened);
            require(actual.terminal == lagrange.back() * current && actual.step == (one - lagrange.back()) * (current - next - expected),
                    "native-domain CRPC basis recurrence differs from committed-column contributions");
        }
        auto weighted = FieldElement::zero();
        auto modified_tail_weight = FieldElement::zero();
        std::size_t tail_cursor = 0;
        crpc_basis_contributions(layout, basis_gamma, chi, [&](CrpcSource source, std::size_t row, std::size_t col, const FieldElement &weight) {
            switch (source)
            {
            case CrpcSource::Left: weighted += weight * left[row * layout.inner + col]; break;
            case CrpcSource::Right: weighted += weight * right[row * layout.columns + col]; break;
            case CrpcSource::Output: weighted += weight * output[row * layout.columns + col]; break;
            case CrpcSource::Tail:
                if (tail_cursor == 0) modified_tail_weight = weight;
                weighted += weight * tail_blocks[tail_cursor / (domain->size - 1)].opening_polynomial->value_at(tail_cursor % (domain->size - 1));
                ++tail_cursor;
                break;
            }
        });
        require(weighted == basis_value && weighted + modified_tail_weight != basis_value, "B8a failed to bind packed tail views");
        require(!crypto::KZG::verify_point_group({verifier_basis}, basis_gamma, {basis_value + FieldElement::one()}, FieldElement::one(), basis_opening, key.vk),
                "changed B8b evaluation passed KZG verification");

        auto invalid_coefficients = basis.opening_polynomial->values();
        invalid_coefficients.push_back(FieldElement::one());
        const auto changed_polynomial = algebra::Polynomial::from_coefficients("undeclared-high-coefficient", std::move(invalid_coefficients));
        const auto changed_basis = crypto::KZG::commit(changed_polynomial.name, changed_polynomial, key);
        const auto changed_value = changed_polynomial.evaluate(basis_gamma);
        const auto changed_opening = crypto::KZG::open_point_group({changed_basis}, basis_gamma, {changed_value}, FieldElement::one(), key);
        require(crypto::KZG::verify_point_group({changed_basis}, basis_gamma, {changed_value}, FieldElement::one(), changed_opening, key.vk) && changed_value != weighted,
                "B8a failed to exclude an independently opened high coefficient");
    }
}

int main(int argc, char **argv)
{
    try
    {
        require(argc == 2, "usage: crpc_cora configs/cora_secure.cfg");
        const auto config = util::load_config(argv[1]);
        const auto graph = data::normalize_graph_input(data::load_dataset(config), config);
        const auto checkpoint = model::load_checkpoint_bundle_parameters(config.checkpoint_bundle);
        const auto &head = checkpoint.hidden_layers.at(0).heads.at(0);
        const auto columns = checkpoint.hidden_layers.at(0).shape.head_dim;
        require(config.dataset == "cora" && graph.num_nodes == 2708 && graph.edges.size() == 13264 && graph.num_features == 1433 && columns == 8,
                "CRPC acceptance requires the complete Cora graph and first registered head");
        const protocol::CrpcLayout projection{graph.num_nodes, graph.num_features, columns, true, 0, 3, 3, 2};
        const protocol::CrpcLayout scoring{graph.num_nodes, columns, 1, false, 3, 3, 3, 2};
        const auto domain = algebra::RootOfUnityDomain::create("in", 4096);
        const auto node_domain = algebra::RootOfUnityDomain::create("node", 4096);
        const auto capacity = std::max(projection.coefficient_capacity(), scoring.coefficient_capacity()) + 1;
        const auto key = acceptance_key(capacity, domain, node_domain);
        std::vector<FieldElement> input, weights, attention;
        input.reserve(graph.num_nodes * graph.num_features);
        weights.reserve(graph.num_features * columns);
        for (const auto &row : graph.features) input.insert(input.end(), row.begin(), row.end());
        for (const auto &row : head.seq_kernel_fp)
            for (const auto value : row)
                weights.push_back(data::quantize_field_at_scale(value, config.quantization.s_w_hidden.at(0).at(0)));
        for (const auto value : head.attn_src_kernel_fp)
            attention.push_back(data::quantize_field_at_scale(value, config.quantization.s_a_src_hidden.at(0).at(0)));
        require(weights.size() == graph.num_features * columns && attention.size() == columns, "Cora checkpoint weight shape changed");

        std::vector<FieldElement> projected(projection.semantic_length()), score(scoring.semantic_length());
        for (std::size_t i = 0; i < graph.num_nodes; ++i)
        {
            for (std::size_t t = 0; t < graph.num_features; ++t)
            {
                const auto &feature = input[i * graph.num_features + t];
                if (feature.is_zero()) continue;
                for (std::size_t j = 0; j < columns; ++j)
                    projected[i * columns + j] += feature * weights[t * columns + j];
            }
            for (std::size_t j = 0; j < columns; ++j) score[i] += projected[i * columns + j] * attention[j];
        }
        check_relation(projection, input, weights, projected, key, domain, node_domain, true);
        check_relation(scoring, projected, attention, score, key, domain, node_domain, true);
        projected.back() += FieldElement::one();
        check_relation(projection, input, weights, projected, key, domain, node_domain, false);
        std::cout << "Cora CRPC module passed for " << graph.num_nodes << " nodes and " << projection.semantic_length() << " projection coordinates\n";
    }
    catch (const std::exception &error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
