#include "huffman.h"

#include <deque>
#include <memory>

class HuffmanTree::Impl {
public:
    struct Node {
        std::shared_ptr<Node> left = nullptr;
        std::shared_ptr<Node> right = nullptr;
        bool list = false;
        int val;
    };

    Impl() {
        root = std::make_shared<Node>();
        cur_node = root;
    }

    std::shared_ptr<Node> root = nullptr;
    std::shared_ptr<Node> cur_node = nullptr;
};

HuffmanTree::HuffmanTree() = default;

void HuffmanTree::Build(const std::vector<uint8_t> &code_lengths,
                        const std::vector<uint8_t> &values) {
    impl_ = std::make_unique<Impl>();

    if (code_lengths.empty()) {
        return;
    }

    uint32_t sum = code_lengths.back();
    std::vector<uint32_t> need_nodes(code_lengths.size());
    need_nodes.back() = code_lengths.back();
    for (int i = static_cast<int>(need_nodes.size()) - 2; i >= 0; --i) {
        need_nodes[i] = code_lengths[i] + (need_nodes[i + 1] + 1) / 2;
        sum += code_lengths[i];
    }

    if (need_nodes[0] > 2 || sum != values.size() || code_lengths.size() > 16) {
        throw std::invalid_argument("");
    }

    size_t cur_ind_val = 0;
    std::deque<std::shared_ptr<Impl::Node>> nodes = {impl_->root};
    for (size_t i = 0; i < code_lengths.size(); ++i) {
        std::deque<std::shared_ptr<Impl::Node>> new_nodes;
        for (auto &node : nodes) {
            if (new_nodes.size() == need_nodes[i]) {
                break;
            }

            node->left = std::make_shared<Impl::Node>();
            new_nodes.push_back(node->left);

            if (new_nodes.size() == need_nodes[i]) {
                break;
            }

            node->right = std::make_shared<Impl::Node>();
            new_nodes.push_back(node->right);
        }

        for (int j = 0; j < code_lengths[i]; ++j) {
            new_nodes.front()->val = values[cur_ind_val++];
            new_nodes.front()->list = true;
            new_nodes.pop_front();
        }

        std::swap(nodes, new_nodes);
    }
}

bool HuffmanTree::Move(bool bit, int &value) {
    if (!impl_) {
        throw std::invalid_argument("");
    }

    auto cur_node = impl_->cur_node;
    if (!cur_node) {
        throw std::invalid_argument("");
    }

    if (!bit) {
        cur_node = cur_node->left;
    } else {
        cur_node = cur_node->right;
    }
    if (!cur_node) {
        throw std::invalid_argument("");
    }

    if (cur_node->list) {
        value = cur_node->val;
        impl_->cur_node = impl_->root;
        return true;
    }

    impl_->cur_node = cur_node;
    return false;
}

HuffmanTree::HuffmanTree(HuffmanTree &&) = default;

HuffmanTree &HuffmanTree::operator=(HuffmanTree &&) = default;

HuffmanTree::~HuffmanTree() = default;
