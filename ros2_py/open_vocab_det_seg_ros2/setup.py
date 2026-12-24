from glob import glob

from setuptools import find_packages, setup

package_name = 'open_vocab_det_seg_ros2'

setup(name=package_name,
      version='0.0.0',
      packages=find_packages(exclude=['test']),
      data_files=[('share/ament_index/resource_index/packages', ['resource/' + package_name]),
                  ('share/' + package_name, ['package.xml']),
                  ('share/' + package_name + '/config', glob('config/*.yaml')), ],
      install_requires=['setuptools', 'ros2-numpy'],
      zip_safe=True,
      maintainer='saad',
      maintainer_email='saadehmd@gmail.com',
      description='TODO: Package description',
      license='TODO: License declaration',
      tests_require=['pytest'],
      )
