#ifndef GEOMETRY_IO_LAS_IO_H_
#define GEOMETRY_IO_LAS_IO_H_

#include "codelibrary/geometry/kernel/point_3d.h"

#include <LASLib/lasreader.hpp>
#include <LASLib/laswriter.hpp>

// Las header.
namespace cl
{
	namespace geometry
	{
		namespace io
		{
			struct LAS_Header
			{
				RPoint3D     minimum;
				RPoint3D     maximum;
				RPoint3D     offset;
				RPoint3D     scale;
				uint8_t      version_major;
				uint8_t      version_minor;
				uint8_t      point_data_format;
				uint32_t     number_of_point_records;
				uint16_t     point_data_record_length;
			};

			// LAS point cloud.
			struct Point_Cloud_LAS
			{
				Point_Cloud_LAS()
				{
					points.resize(0);
					classifications.resize(0);
					R.resize(0);
					G.resize(0);
					B.resize(0);
				}
				cl::Array<RPoint3D>   points;
				cl::Array<int>        classifications;
				cl::Array<U16>        R;
				cl::Array<U16>        G;
				cl::Array<U16>        B;
				LAS_Header header;
			};

			template<typename T>
			bool read_LAS(std::string file_name, Point_Cloud_LAS& point_cloud)
			{
				LASreadOpener lro;
				lro.set_file_name(file_name.c_str());
				LASreader* las_reader = lro.open();

				if (las_reader == nullptr)
				{
					std::cout << file_name + " not exist..." << std::endl;
					return false;
				}

				// The las header information.
				point_cloud.header.version_major = las_reader->header.version_major;
				point_cloud.header.version_minor = las_reader->header.version_minor;
				point_cloud.header.point_data_format = las_reader->header.point_data_format;
				point_cloud.header.number_of_point_records = las_reader->header.number_of_point_records;
				point_cloud.header.point_data_record_length = las_reader->header.point_data_record_length;

				point_cloud.header.minimum = RPoint3D(las_reader->header.min_x, las_reader->header.min_y, las_reader->header.min_z);
				point_cloud.header.maximum = RPoint3D(las_reader->header.max_x, las_reader->header.max_y, las_reader->header.max_z);
				point_cloud.header.offset = RPoint3D(las_reader->header.x_offset, las_reader->header.y_offset, las_reader->header.z_offset);
				point_cloud.header.scale = RPoint3D(las_reader->header.x_scale_factor, las_reader->header.y_scale_factor, las_reader->header.z_scale_factor);

				// Read points.
				uint32_t i = 0;
				while (las_reader->read_point())
				{
					LASpoint& point_reader = las_reader->point;
					double x = point_reader.get_x();
					double y = point_reader.get_y();
					double z = point_reader.get_z();
					point_cloud.points.push_back(RPoint3D(x, y, z));
					point_cloud.classifications.push_back(point_reader.get_classification());
					point_cloud.R.push_back(point_reader.get_R());
					point_cloud.G.push_back(point_reader.get_G());
					point_cloud.B.push_back(point_reader.get_B());

					++i;
				}

				las_reader->close();
				delete las_reader;
				las_reader = nullptr;

				return true;
			}

			template<typename T>
			bool write_LAS(std::string file_name, Point_Cloud_LAS& point_cloud)
			{
				LASwriteOpener lwo;
				lwo.set_file_name(file_name.c_str());

				LASheader las_header;
				las_header.version_major = point_cloud.header.version_major;
				las_header.version_minor = point_cloud.header.version_minor;
				las_header.point_data_format = point_cloud.header.point_data_format;
				las_header.number_of_point_records = point_cloud.header.number_of_point_records;
				las_header.point_data_record_length = point_cloud.header.point_data_record_length;
				las_header.max_x = point_cloud.header.maximum[0];
				las_header.max_y = point_cloud.header.maximum[1];
				las_header.max_z = point_cloud.header.maximum[2];
				las_header.min_x = point_cloud.header.minimum[0];
				las_header.min_y = point_cloud.header.minimum[1];
				las_header.min_z = point_cloud.header.minimum[2];
				las_header.x_offset = point_cloud.header.offset[0];
				las_header.y_offset = point_cloud.header.offset[1];
				las_header.z_offset = point_cloud.header.offset[2];
				las_header.x_scale_factor = point_cloud.header.scale[0];
				las_header.y_scale_factor = point_cloud.header.scale[1];
				las_header.z_scale_factor = point_cloud.header.scale[2];

				LASwriter* las_writer = lwo.open(&las_header);

				if (las_writer == nullptr)
				{
					std::cout << "Cannot open " + file_name + "..." << std::endl;
					return false;
				}

				LASpoint las_point;
				las_point.init(&las_header, las_header.point_data_format, las_header.point_data_record_length, nullptr);

				for (uint32_t i = 0; i < point_cloud.points.size(); ++i)
				{
					las_point.set_x(point_cloud.points[i].x);
					las_point.set_y(point_cloud.points[i].y);
					las_point.set_z(point_cloud.points[i].z);

					if (!point_cloud.R.empty())
					{
						las_point.set_R(point_cloud.R[i]);
						las_point.set_G(point_cloud.G[i]);
						las_point.set_B(point_cloud.B[i]);
					}

					if (!point_cloud.classifications.empty())
					{
						las_point.set_classification(point_cloud.classifications[i]);
					}

					las_writer->write_point(&las_point);
					las_writer->update_inventory(&las_point);
				}

				las_writer->update_header(&las_header, TRUE);
				las_writer->close();
				delete las_writer;
				las_writer = nullptr;

				return true;
			}
		}
	}
}

#endif