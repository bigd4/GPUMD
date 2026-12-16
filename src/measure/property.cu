/*
    Copyright 2017 Zheyong Fan and GPUMD development team
    This file is part of GPUMD.
    GPUMD is free software: you can redistribute it and/or modify
    it under the terms of the GNU General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version.
    GPUMD is distributed in the hope that it will be useful,
    but WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
    GNU General Public License for more details.
    You should have received a copy of the GNU General Public License
    along with GPUMD.  If not, see <http://www.gnu.org/licenses/>.
*/

#include "property.cuh"
#include <cstring>
#include <unordered_set>


bool Property::needs_per_atom_virial(int) const
{
  // These properties either ignore the physical virial or sum a whole
  // component plane. In particular the XYZ header only needs the total.
  static const std::unordered_set<std::string> total_only = {
    "dump_thermo", "dump_position", "dump_velocity", "dump_force", "dump_restart",
    "dump_exyz", "dump_netcdf", "dump_cg", "compute_adf", "compute_angular_rdf",
    "compute_chunk", "compute_dpdt", "compute_dos", "compute_msd", "compute_orientorder",
    "compute_rdf", "compute_sdc", "compute_viscosity", "lsqt"};
  return total_only.count(property_name) == 0;
}

Property::Property(void)
{
  // nothing now
}
  
Property::~Property(void)
{
  // nothing now
}
