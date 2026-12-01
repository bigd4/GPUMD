#include "gas-opes.cuh"
#include "gas-neighbor-list.cuh"
#include "model/read_xyz.cuh"
#include <c10/cuda/CUDAStream.h>
#include <algorithm>
#include <chrono>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace {

constexpr int OPES_STATE_VERSION = 1;
constexpr int OPES_CHECKPOINT_VERSION = 2;
constexpr const char* STATE_KEYS[] = {
  "opes_kernel_centers",
  "opes_kernel_sigmas",
  "opes_kernel_heights",
  "opes_state_scalars",
  "opes_sigma0",
  "opes_av_cv",
  "opes_av_m2",
  "opes_state_metadata"};

int read_integer(torch::serialize::InputArchive& archive, const char* key)
{
  torch::Tensor value;
  archive.read(key, value);
  if (value.dim() != 0 || value.scalar_type() != torch::kInt64) {
    throw std::runtime_error(std::string("Invalid OPES checkpoint integer: ") + key);
  }
  const auto number = value.item<int64_t>();
  if (number < std::numeric_limits<int>::min() || number > std::numeric_limits<int>::max()) {
    throw std::runtime_error(std::string("Out-of-range OPES checkpoint integer: ") + key);
  }
  return static_cast<int>(number);
}

torch::Tensor read_applied(
  torch::serialize::InputArchive& archive, const char* key, at::IntArrayRef shape)
{
  torch::Tensor value;
  archive.read(key, value);
  if (value.sizes() != shape || value.scalar_type() != torch::kFloat64 ||
      !torch::isfinite(value).all().item<bool>()) {
    throw std::runtime_error(std::string("Invalid OPES checkpoint tensor: ") + key);
  }
  return value.to(torch::kCUDA);
}

std::string trim(std::string value)
{
  const auto first = value.find_first_not_of(" \t\r\n");
  if (first == std::string::npos) {
    return "";
  }
  const auto last = value.find_last_not_of(" \t\r\n");
  return value.substr(first, last - first + 1);
}

std::string unquote(std::string value)
{
  value = trim(value);
  if (
    value.size() >= 2 &&
    ((value.front() == '"' && value.back() == '"') ||
     (value.front() == '\'' && value.back() == '\''))) {
    return value.substr(1, value.size() - 2);
  }
  return value;
}

std::unordered_map<std::string, std::string> read_flat_config(const std::string& path)
{
  std::ifstream input(path);
  if (!input) {
    throw std::runtime_error("Cannot open OPES configuration: " + path);
  }
  std::unordered_map<std::string, std::string> result;
  std::string line;
  while (std::getline(input, line)) {
    const auto hash = line.find('#');
    if (hash != std::string::npos) {
      line = line.substr(0, hash);
    }
    const auto colon = line.find(':');
    if (colon == std::string::npos) {
      continue;
    }
    const std::string key = trim(line.substr(0, colon));
    const std::string value = unquote(line.substr(colon + 1));
    if (!key.empty()) {
      result[key] = value;
    }
  }
  return result;
}

bool parse_bool(const std::string& raw)
{
  std::string value = raw;
  for (char& ch : value) {
    ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
  }
  if (value == "true" || value == "yes" || value == "on" || value == "1") {
    return true;
  }
  if (value == "false" || value == "no" || value == "off" || value == "0") {
    return false;
  }
  throw std::runtime_error("Expected a boolean value, got: " + raw);
}

void ensure_header(
  const std::string& path,
  const std::vector<std::string>& fields,
  const std::vector<std::pair<std::string, std::string>>& metadata)
{
  std::ostringstream expected;
  expected << "#! FIELDS";
  for (const auto& field : fields) {
    expected << ' ' << field;
  }
  std::ifstream existing(path, std::ios::binary | std::ios::ate);
  if (existing && existing.tellg() > 0) {
    existing.close();
    std::ifstream input(path);
    std::string first_line;
    std::getline(input, first_line);
    if (trim(first_line) != expected.str()) {
      throw std::runtime_error(
        "Existing OPES log has an incompatible FIELDS header: " + path);
    }
    return;
  }
  std::ofstream output(path, std::ios::out);
  if (!output) {
    throw std::runtime_error("Cannot create OPES log: " + path);
  }
  output << expected.str() << '\n';
  for (const auto& item : metadata) {
    output << "#! SET " << item.first << ' ' << item.second << '\n';
  }
}

} // namespace

OPESConfig OPESConfig::from_file(const std::string& path, int n_atoms)
{
  OPESConfig result;
  Config base;
  base.n_atoms = n_atoms;
  result.common = Config::fromFile(path, base);
  const auto values = read_flat_config(path);
  if (values.count("opes_max_kernels"))
    result.max_kernels = std::stoi(values.at("opes_max_kernels"));
  if (values.count("opes_state_interval"))
    result.state_interval = std::stoi(values.at("opes_state_interval"));
  if (values.count("opes_state_path"))
    result.state_path = values.at("opes_state_path");
  if (values.count("opes_kernels_path"))
    result.kernels_path = values.at("opes_kernels_path");
  if (values.count("opes_stop_on_status"))
    result.stop_on_status = parse_bool(values.at("opes_stop_on_status"));
  if (values.count("opes_stop_status"))
    result.stop_status = std::stoi(values.at("opes_stop_status"));

  if (result.common.n_atoms != n_atoms)
    throw std::runtime_error("GAScfg n_atoms does not match model.xyz for OPES.");
  if (result.common.cv_size <= 0 || result.common.cv_log_interval <= 0)
    throw std::runtime_error("OPES cv_size and cv_log_interval must be positive.");
  if (result.common.neighbor_rc <= 0 || result.common.max_neighbors <= 0)
    throw std::runtime_error("OPES neighbor_rc and max_neighbors must be positive.");
  if (result.max_kernels <= 0 || result.state_interval < 0)
    throw std::runtime_error("opes_max_kernels must be positive and opes_state_interval non-negative.");
  if (result.common.cv_log_path.empty() || result.state_path.empty() || result.kernels_path.empty())
    throw std::runtime_error("OPES log, state, and kernel paths must not be empty.");
  return result;
}

void OPESConfig::print() const
{
  common.print();
  std::cout << "[OPEScfg] Max kernels: " << max_kernels << '\n';
  std::cout << "[OPEScfg] State path: " << state_path << '\n';
  std::cout << "[OPEScfg] State interval: " << state_interval << '\n';
  std::cout << "[OPEScfg] Kernels path: " << kernels_path << '\n';
  std::cout << "[OPEScfg] Stop on status: " << stop_on_status << '\n';
  std::cout << "[OPEScfg] Stop status: " << stop_status << std::endl;
}

TorchOPES::TorchOPES(const std::string& model_path, const std::string& cfg_path, int n_atoms)
  : n_atoms_(n_atoms)
{
  initialize(model_path, cfg_path);
  initialize_state();
}

TorchOPES::TorchOPES(
  const std::string& model_path,
  const std::string& cfg_path,
  const std::string& state_path,
  int n_atoms)
  : n_atoms_(n_atoms)
{
  initialize(model_path, cfg_path);
  config_.state_path = state_path;
  load_state(state_path);
}

void TorchOPES::initialize(const std::string& model_path, const std::string& cfg_path)
{
  config_ = OPESConfig::from_file(cfg_path, n_atoms_);
  config_.print();
  model_runner_ = std::make_unique<GASModelRunner>(
    model_path,
    "opes",
    n_atoms_,
    config_.common.cv_size,
    n_atoms_ * config_.common.max_neighbors,
    0,
    config_.max_kernels);
  cell_count_.resize(n_atoms_);
  cell_count_sum_.resize(n_atoms_);
  cell_contents_.resize(n_atoms_);
  nn_radial_.resize(n_atoms_);
  nl_radial_.resize(n_atoms_ * config_.common.max_neighbors);
  cpu_box_.resize(9);
  std::cout << "[OPES-Info] Loaded " << model_runner_->backend()
            << " model " << model_path << std::endl;
}

void TorchOPES::initialize_state()
{
  const auto dictionary = model_runner_->initialize_opes_state(config_.max_kernels);
  for (const char* key : STATE_KEYS) {
    if (!dictionary.contains(key)) {
      throw std::runtime_error(std::string("OPES initialize_state is missing key: ") + key);
    }
    state_[key] = dictionary.at(key);
  }
  const auto scalars = state_.at("opes_state_scalars");
  if (scalars.numel() < 14 || std::lround(scalars[13].item<double>()) != OPES_STATE_VERSION) {
    throw std::runtime_error("Unsupported OPES state version returned by TorchScript model.");
  }
  now_step_ = 0;
  status_ = 0;
}

void TorchOPES::load_state(const std::string& path)
{
  torch::serialize::InputArchive archive;
  archive.load_from(path);
  for (const char* key : STATE_KEYS) {
    torch::Tensor tensor;
    archive.read(key, tensor);
    state_[key] = tensor.to(torch::kCUDA);
  }
  now_step_ = read_integer(archive, "next_step");
  if (now_step_ < 0)
    throw std::runtime_error("Negative OPES checkpoint next_step.");
  const auto scalars = state_.at("opes_state_scalars");
  if (scalars.numel() < 14 || std::lround(scalars[13].item<double>()) != OPES_STATE_VERSION) {
    throw std::runtime_error("Unsupported OPES checkpoint state version: " + path);
  }
  const int64_t saved_capacity = state_.at("opes_kernel_centers").size(0);
  if (saved_capacity > config_.max_kernels) {
    throw std::runtime_error(
      "OPES checkpoint capacity exceeds opes_max_kernels; increase the configured capacity.");
  }
  if (saved_capacity < config_.max_kernels) {
    const int64_t extra = config_.max_kernels - saved_capacity;
    const auto center_options = state_.at("opes_kernel_centers").options();
    const auto height_options = state_.at("opes_kernel_heights").options();
    state_["opes_kernel_centers"] = torch::cat(
      {state_.at("opes_kernel_centers"),
       torch::zeros({extra, config_.common.cv_size}, center_options)},
      0);
    state_["opes_kernel_sigmas"] = torch::cat(
      {state_.at("opes_kernel_sigmas"),
       torch::zeros({extra, config_.common.cv_size}, center_options)},
      0);
    state_["opes_kernel_heights"] = torch::cat(
      {state_.at("opes_kernel_heights"), torch::zeros({extra}, height_options)}, 0);
    std::cout << "[OPES-Info] Expanded checkpoint kernel capacity from " << saved_capacity
              << " to " << config_.max_kernels << std::endl;
  }
  const auto expected_state = model_runner_->initialize_opes_state(config_.max_kernels);
  if (!expected_state.contains("opes_state_metadata")) {
    throw std::runtime_error("OPES model does not expose checkpoint compatibility metadata.");
  }
  const auto actual_metadata = state_.at("opes_state_metadata").reshape({-1});
  const auto expected_metadata = expected_state.at("opes_state_metadata").reshape({-1});
  if (
    actual_metadata.sizes() != expected_metadata.sizes() ||
    !torch::allclose(actual_metadata, expected_metadata, 1.0e-12, 1.0e-14)) {
    throw std::runtime_error(
      "OPES checkpoint scientific/algorithmic settings do not match the loaded model.");
  }
  state_["opes_state_scalars"][12] = 0.0;
  const auto keys = archive.keys();
  if (std::find(keys.begin(), keys.end(), "opes_checkpoint_version") != keys.end()) {
    if (read_integer(archive, "opes_checkpoint_version") != OPES_CHECKPOINT_VERSION)
      throw std::runtime_error("Unsupported OPES checkpoint format: " + path);
    if (now_step_ == 0 || read_integer(archive, "applied_step") != now_step_ - 1)
      throw std::runtime_error("Inconsistent OPES checkpoint applied_step and next_step.");
    status_ = read_integer(archive, "applied_status");
    applied_bias_ = read_applied(archive, "applied_bias", {});
    applied_force_ = read_applied(archive, "applied_force", {n_atoms_, 3});
    applied_virial_ = read_applied(archive, "applied_virial", {9});
    restart_positions_ = read_applied(archive, "restart_positions", {n_atoms_, 3});
    restart_cell_ = read_applied(archive, "restart_cell", {3, 3});
    std::cout << "[OPES-Info] Restored checkpoint with applied bias at next step " << now_step_
              << " from " << path << std::endl;
  } else {
    for (const auto& key : keys) {
      if (key.rfind("applied_", 0) == 0 || key.rfind("restart_", 0) == 0)
        throw std::runtime_error("Missing OPES checkpoint format version: " + path);
    }
    std::cerr << "[OPES-Warn] Legacy checkpoint has no saved applied bias. Recomputing the "
                 "initial force from stored kernels; a deposition-step continuation may differ "
                 "from an uninterrupted trajectory." << std::endl;
  }
  restart_force_refresh_pending_ = true;
  state_dirty_ = false;
}

void TorchOPES::begin_run(Box& box, const GPU_Vector<double>& positions)
{
  if (!applied_force_.defined())
    return;
  // Check the complete atomic restart before Force::compute rewraps positions.
  box_to_tri(box);
  const auto cell = torch::from_blob(cpu_box_.data(), {3, 3}, torch::kFloat64);
  const auto current = from_cuda_memory((double*)positions.data(), positions.size())
                         .reshape({3, -1}).transpose(0, 1);
  if (!torch::equal(current, restart_positions_.to(torch::kCUDA)) ||
      !torch::equal(cell, restart_cell_.cpu()))
    throw std::runtime_error("OPES checkpoint geometry does not match the atomic restart.");
  restart_force_refresh_pending_ = true;
}

bool TorchOPES::checkpoint_due() const
{
  return state_dirty_ && config_.state_interval > 0 && now_step_ > 1 &&
         (now_step_ - 1) % config_.state_interval == 0;
}

void TorchOPES::checkpoint(Box& box, const std::vector<double>& full_step_positions)
{
  torch::NoGradGuard no_grad;
  box_to_tri(box);
  const auto positions = torch::from_blob(
    const_cast<double*>(full_step_positions.data()), {3, n_atoms_}, torch::kFloat64).transpose(0, 1);
  const auto cell = torch::from_blob(cpu_box_.data(), {3, 3}, torch::kFloat64);
  const std::string temporary = config_.state_path + ".tmp";
  using NamedTensor = std::pair<const char*, torch::Tensor>;
  std::vector<NamedTensor> fields;
  fields.reserve(std::size(STATE_KEYS) + 5);
  for (const char* key : STATE_KEYS)
    fields.emplace_back(key, state_.at(key));
  fields.emplace_back("applied_bias", applied_bias_);
  fields.emplace_back("applied_force", applied_force_);
  fields.emplace_back("applied_virial", applied_virial_);
  fields.emplace_back("restart_positions", positions);
  fields.emplace_back("restart_cell", cell);

  // Every key keeps its own shape and dtype. Views of a common backing tensor
  // allow Torch's archive writer to emit one storage record per dtype.
  const bool same_layout = checkpoint_counters_.defined() && std::equal(
    fields.begin(), fields.end(), checkpoint_tensors_.begin(), checkpoint_tensors_.end(),
    [](const NamedTensor& field, const torch::Tensor& host) {
      return field.second.sizes() == host.sizes() && field.second.scalar_type() == host.scalar_type() &&
             (!field.second.is_non_overlapping_and_dense() || field.second.strides() == host.strides());
    });
  if (!same_layout) {
    std::vector<torch::Tensor> views;
    views.reserve(fields.size());
    std::unordered_map<at::ScalarType, int64_t> sizes, offsets;
    std::unordered_map<at::ScalarType, torch::Tensor> storage;
    for (const auto& field : fields)
      sizes[field.second.scalar_type()] += field.second.numel();
    for (const auto& entry : sizes) {
      storage[entry.first] = torch::empty(
        {entry.second}, torch::TensorOptions().dtype(entry.first).device(torch::kCPU).pinned_memory(true));
    }
    for (const auto& field : fields) {
      const auto dtype = field.second.scalar_type();
      auto slice = storage.at(dtype).narrow(0, offsets[dtype], field.second.numel());
      auto view = field.second.is_non_overlapping_and_dense()
        ? slice.as_strided(field.second.sizes(), field.second.strides())
        : slice.view(field.second.sizes());
      offsets[dtype] += field.second.numel();
      views.push_back(view);
    }
    checkpoint_counters_ = torch::empty({4}, torch::kInt64);
    checkpoint_tensors_ = std::move(views);
  }
  auto* counters = checkpoint_counters_.data_ptr<int64_t>();
  counters[0] = now_step_;
  counters[1] = OPES_CHECKPOINT_VERSION;
  counters[2] = now_step_ - 1;
  counters[3] = status_;
  torch::serialize::OutputArchive archive;
  for (size_t i = 0; i < fields.size(); ++i)
    checkpoint_tensors_[i].copy_(fields[i].second, /*non_blocking=*/true);
  for (size_t i = 0; i < std::size(STATE_KEYS); ++i)
    archive.write(fields[i].first, checkpoint_tensors_[i]);
  archive.write("next_step", checkpoint_counters_[0]);
  archive.write("opes_checkpoint_version", checkpoint_counters_[1]);
  archive.write("applied_step", checkpoint_counters_[2]);
  archive.write("applied_status", checkpoint_counters_[3]);
  for (size_t i = std::size(STATE_KEYS); i < fields.size(); ++i)
    archive.write(fields[i].first, checkpoint_tensors_[i]);
  c10::cuda::getCurrentCUDAStream().synchronize();
  archive.save_to(temporary);
  const auto atoms = atomic_restart_path();
  const auto previous = atoms + ".previous";
  const bool had_atoms = std::filesystem::exists(atoms);
  if (had_atoms) {
    if (!std::filesystem::is_regular_file(atoms))
      throw std::runtime_error("OPES atomic restart path is not a regular file: " + atoms);
    std::filesystem::rename(atoms, previous);
  }
  try {
    std::filesystem::rename(atoms + ".tmp", atoms);
    std::filesystem::rename(temporary, config_.state_path);
  } catch (...) {
    if (had_atoms)
      std::filesystem::rename(previous, atoms);
    throw;
  }
  if (had_atoms)
    std::filesystem::remove(previous);
  restart_positions_ = checkpoint_tensors_[std::size(STATE_KEYS) + 3];
  restart_cell_ = checkpoint_tensors_[std::size(STATE_KEYS) + 4];
  state_dirty_ = false;
}

void TorchOPES::update_state(const torch::Dict<std::string, torch::Tensor>& output)
{
  for (const char* key : STATE_KEYS) {
    if (!output.contains(key)) {
      throw std::runtime_error(std::string("OPES forward output is missing state key: ") + key);
    }
    state_[key] = output.at(key);
  }
}

void TorchOPES::compute_large_box(Box& box, const GPU_Vector<double>& positions)
{
  constexpr int block_size = 64;
  const int grid_size = (n_atoms_ - 1) / block_size + 1;
  const double cell_cutoff = 0.5 * config_.common.neighbor_rc;
  int bins[3];
  box.get_num_bins(cell_cutoff, bins);
  find_cell_list(
    cell_cutoff,
    bins,
    box,
    positions,
    cell_count_,
    cell_count_sum_,
    cell_contents_);
  gas_neighbor::find_neighbor_list_large_box<<<grid_size, block_size>>>(
    config_.common.neighbor_rc,
    config_.common.max_neighbors,
    n_atoms_,
    bins[0],
    bins[1],
    bins[2],
    box,
    cell_count_.data(),
    cell_count_sum_.data(),
    cell_contents_.data(),
    positions.data(),
    positions.data() + n_atoms_,
    positions.data() + 2 * n_atoms_,
    nn_radial_.data(),
    nl_radial_.data());
  torch::cuda::synchronize();
}

void TorchOPES::get_neighbor_list(Box& box, const GPU_Vector<double>& positions)
{
  nn_radial_.fill(-1);
  nl_radial_.fill(-1);
  compute_large_box(box, positions);
}

torch::Tensor TorchOPES::from_cuda_memory(double* array, int size)
{
  return torch::from_blob(
    array, {size}, torch::TensorOptions().dtype(torch::kFloat64).device(torch::kCUDA));
}

void TorchOPES::box_to_tri(Box& box)
{
  cpu_box_[0] = box.cpu_h[0];
  cpu_box_[1] = box.cpu_h[3];
  cpu_box_[2] = box.cpu_h[6];
  cpu_box_[3] = box.cpu_h[1];
  cpu_box_[4] = box.cpu_h[4];
  cpu_box_[5] = box.cpu_h[7];
  cpu_box_[6] = box.cpu_h[2];
  cpu_box_[7] = box.cpu_h[5];
  cpu_box_[8] = box.cpu_h[8];
}

void TorchOPES::log_colvar(
  const torch::Dict<std::string, torch::Tensor>& output, int evaluated_step)
{
  std::vector<std::string> fields = {"step", "bias"};
  for (int dim = 0; dim < config_.common.cv_size; ++dim)
    fields.push_back("cv_" + std::to_string(dim));
  const std::vector<std::string> tail = {
    "mean_bias_force",
    "extra_bias",
    "rct",
    "zed",
    "neff",
    "nker",
    "work",
    "excluded",
    "status",
    "deposited",
    "merge_count",
    "logweight",
    "probability"};
  fields.insert(fields.end(), tail.begin(), tail.end());
  ensure_header(
    config_.common.cv_log_path,
    fields,
    {{"opes_state_version", std::to_string(OPES_STATE_VERSION)},
     {"cv_size", std::to_string(config_.common.cv_size)}});

  const auto cv = output.at("cv_now").detach().to(torch::kCPU).reshape({-1});
  const auto force = output.at("forces").detach();
  const double mean_force = force.norm(2, 1).mean().item<double>();
  std::ofstream file(config_.common.cv_log_path, std::ios::app);
  file << std::setprecision(17) << evaluated_step << ' '
       << output.at("bias").item<double>();
  for (int dim = 0; dim < config_.common.cv_size; ++dim)
    file << ' ' << cv[dim].item<double>();
  file << ' ' << mean_force << ' '
       << output.at("opes_extra_bias").item<double>() << ' '
       << output.at("opes_rct").item<double>() << ' '
       << output.at("opes_zed").item<double>() << ' '
       << output.at("opes_neff").item<double>() << ' '
       << output.at("opes_nker").item<double>() << ' '
       << output.at("opes_work").item<double>() << ' '
       << output.at("opes_excluded").item<double>() << ' ' << status_ << ' '
       << output.at("opes_deposited").item<double>() << ' '
       << output.at("opes_merge_count").item<double>() << ' '
       << output.at("opes_logweight").item<double>() << ' '
       << output.at("opes_probability").item<double>() << '\n';
}

void TorchOPES::log_kernel(
  const torch::Dict<std::string, torch::Tensor>& output, int evaluated_step)
{
  if (output.at("opes_deposited").item<double>() < 0.5) {
    return;
  }
  std::vector<std::string> fields = {"step"};
  for (int dim = 0; dim < config_.common.cv_size; ++dim)
    fields.push_back("cv_" + std::to_string(dim));
  for (int dim = 0; dim < config_.common.cv_size; ++dim)
    fields.push_back("sigma_cv_" + std::to_string(dim));
  const std::vector<std::string> tail = {"height", "logweight", "merge_count", "nker"};
  fields.insert(fields.end(), tail.begin(), tail.end());
  ensure_header(
    config_.kernels_path,
    fields,
    {{"opes_state_version", std::to_string(OPES_STATE_VERSION)}});
  const auto cv = output.at("cv_now").detach().to(torch::kCPU).reshape({-1});
  const auto sigma = output.at("opes_last_sigma").detach().to(torch::kCPU).reshape({-1});
  std::ofstream file(config_.kernels_path, std::ios::app);
  file << std::setprecision(17) << evaluated_step;
  for (int dim = 0; dim < config_.common.cv_size; ++dim)
    file << ' ' << cv[dim].item<double>();
  for (int dim = 0; dim < config_.common.cv_size; ++dim)
    file << ' ' << sigma[dim].item<double>();
  file << ' ' << output.at("opes_last_height").item<double>() << ' '
       << output.at("opes_logweight").item<double>() << ' '
       << output.at("opes_merge_count").item<double>() << ' '
       << output.at("opes_nker").item<double>() << '\n';
}

void TorchOPES::compute(
  Box& box,
  const GPU_Vector<int>&,
  const GPU_Vector<double>& positions,
  GPU_Vector<double>& potentials,
  GPU_Vector<double>& forces,
  GPU_Vector<double>& virial)
{
  if (positions.size() / 3 != n_atoms_)
    throw std::runtime_error("n_atoms in OPES GAScfg differs from model.xyz.");
  if (restart_force_refresh_pending_ && applied_force_.defined()) {
    apply_bias(applied_bias_, applied_force_, applied_virial_, potentials, forces, virial);
    restart_force_refresh_pending_ = false;
    return;
  }
  box_to_tri(box);
  get_neighbor_list(box, positions);

  auto nn = torch::from_blob(
    nn_radial_.data(),
    {n_atoms_},
    torch::TensorOptions().dtype(torch::kInt).device(torch::kCUDA));
  if (nn.max().item<int>() > config_.common.max_neighbors) {
    throw std::runtime_error("OPES neighbor list exceeded max_neighbors; increase GAScfg capacity.");
  }
  auto nl = torch::from_blob(
    nl_radial_.data(),
    {n_atoms_ * config_.common.max_neighbors},
    torch::TensorOptions().dtype(torch::kInt).device(torch::kCUDA));
  auto side_array = gas_neighbor::to_side_array(nl, n_atoms_);
  auto position = from_cuda_memory((double*)positions.data(), positions.size())
                    .detach().clone().reshape({3, -1}).transpose(0, 1);
  auto cell = torch::from_blob(cpu_box_.data(), {3, 3}, torch::kFloat64).to(torch::kCUDA);

  torch::Dict<std::string, torch::Tensor> inputs;
  inputs.insert("positions", position);
  inputs.insert("cell", cell);
  inputs.insert("side_array", side_array);
  inputs.insert(
    "opes_step",
    torch::tensor(static_cast<int64_t>(now_step_), torch::TensorOptions().dtype(torch::kLong).device(torch::kCUDA)));
  for (const char* key : STATE_KEYS)
    inputs.insert(key, state_.at(key));

  const int evaluated_step = now_step_;
  auto output = model_runner_->run(inputs);
  status_ = output.at("status").item<int64_t>();
  const auto bias = output.at("bias");
  const auto bias_force = output.at("forces");
  const auto bias_virial = output.at("virial");
  apply_bias(bias, bias_force, bias_virial, potentials, forces, virial);

  if (restart_force_refresh_pending_) {
    restart_force_refresh_pending_ = false;
    return;
  }

  const bool capacity_exceeded =
    output.at("opes_state_scalars")[12].item<double>() > 0.5;
  if (capacity_exceeded) {
    // The model rolled back the attempted update.  Do not overwrite the last
    // paired OPES/atomic checkpoint: this failure is detected after the MD
    // engine's first half-step, so the current in-memory atomic state is not a
    // valid full-step restart.  The previous periodic checkpoint remains the
    // scientifically safe recovery point.
    state_dirty_ = false;
    throw std::runtime_error(
      "OPES kernel capacity exceeded and the attempted update was rolled back. "
      "The last paired checkpoint was preserved; increase opes_max_kernels and restart "
      "from " + config_.state_path + " and " + atomic_restart_path() + ".");
  }
  if (evaluated_step % config_.common.cv_log_interval == 0)
    log_colvar(output, evaluated_step);
  log_kernel(output, evaluated_step);
  update_state(output);
  // Retain the output storage. Transfers to the host occur only on a checkpoint.
  applied_bias_ = bias.detach();
  applied_force_ = bias_force.detach();
  applied_virial_ = bias_virial.detach();
  ++now_step_;
  state_dirty_ = true;
}

void TorchOPES::apply_bias(
  const torch::Tensor& bias, const torch::Tensor& force, const torch::Tensor& virial,
  GPU_Vector<double>& potentials, GPU_Vector<double>& forces, GPU_Vector<double>& virials)
{
  auto potential = from_cuda_memory(potentials.data(), n_atoms_);
  auto atom_force = from_cuda_memory(forces.data(), 3 * n_atoms_).reshape({3, -1}).transpose(0, 1);
  auto atom_virial = from_cuda_memory(virials.data(), 9 * n_atoms_).reshape({9, -1}).transpose(0, 1);
  potential += bias.unsqueeze(0) / n_atoms_;
  atom_force += force;
  atom_virial += virial.unsqueeze(0) / n_atoms_;
  torch::cuda::synchronize();
}

bool TorchOPES::should_stop() const
{
  if (!config_.stop_on_status)
    return false;
  return config_.stop_status == 0 ? status_ != 0 : status_ == config_.stop_status;
}

std::unique_ptr<TorchOPES>
TorchOPES::parse_OPES(const char** param, int num_param, int number_of_atoms)
{
  if (num_param == 3) {
    return std::make_unique<TorchOPES>(param[1], param[2], number_of_atoms);
  }
  if (num_param == 4) {
    return std::make_unique<TorchOPES>(param[1], param[2], param[3], number_of_atoms);
  }
  throw std::runtime_error(
    "OPES syntax: OPES model.pt GAScfg.yaml [OPES_STATE.pt]");
}
