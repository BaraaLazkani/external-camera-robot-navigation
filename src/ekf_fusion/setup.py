from setuptools import find_packages, setup

package_name = 'ekf_fusion'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/ekf_fusion']),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/config', ['config/ekf_params.yaml']),
        ('share/' + package_name + '/launch', ['launch/fusion.launch.py']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Baraa Lazkani',
    maintainer_email='baraa@todo.com',
    description='Vision-Based External Localization — ekf_fusion package',
    license='MIT',
    entry_points={
        'console_scripts': [
            'ekf_node = ekf_fusion.ekf_node:main',
        ],
    },
)
